#include <iostream>
#include <vector>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <random>
#include <sstream>
#include <numeric>
#include <string>
#include <limits>
#include <chrono>

using namespace std;

/*
    mTSP as a NON-COOPERATIVE GAME with RANDOM DEPOT SELECTION
    
    - Each salesman is a PLAYER.
    - Players COMPETE for nodes (cities).
    - State is a feasible partition: each city belongs to exactly ONE player.
    - Allowed unilateral deviations:
        (1) MOVE: player takes one city from another player
        (2) SWAP: player swaps one of its cities with another player's city
    - Each player minimizes its own utility:
        U_p = (route length of player p) + lambda * |load_p - avgLoad|
    - Nash solution (local): no player can improve its utility by a single MOVE or SWAP.
    - Depot is selected RANDOMLY for each trial
*/

struct City { double x, y; };

int N = 0;
vector<City> cities;
vector<vector<double>> distMat;

double euclid(const City& a, const City& b) {
    return hypot(a.x - b.x, a.y - b.y);
}

void readTSPLIB(const string& file) {
    ifstream in(file);
    if (!in) {
        cerr << "Cannot open file: " << file << "\n";
        exit(1);
    }

    string s;
    while (getline(in, s)) {
        if (s.find("DIMENSION") != string::npos) {
            for (char& c : s) if (c == ':') c = ' ';
            string tmp;
            stringstream ss(s);
            ss >> tmp >> N;
        }
        if (s == "NODE_COORD_SECTION") break;
    }

    if (N <= 0) {
        cerr << "Failed to read DIMENSION.\n";
        exit(1);
    }

    cities.resize(N);
    for (int i = 0; i < N; i++) {
        int id;
        in >> id >> cities[i].x >> cities[i].y;
    }

    distMat.assign(N, vector<double>(N));
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            distMat[i][j] = euclid(cities[i], cities[j]);
}

double routeCost(const vector<int>& route) {
    double total = 0.0;
    for (int i = 0; i + 1 < (int)route.size(); i++)
        total += distMat[route[i]][route[i + 1]];
    return total;
}

double totalCost(const vector<vector<int>>& routes) {
    double total = 0.0;
    for (auto& rt : routes) total += routeCost(rt);
    return total;
}

/* ================= 2-opt ================= */
void twoOptRoute(vector<int>& rt) {
    int m = (int)rt.size();
    if (m <= 4) return;

    bool improved = true;
    while (improved) {
        improved = false;
        for (int i = 0; i < m - 3; i++) {
            for (int j = i + 2; j < m - 1; j++) {
                int a = rt[i], b = rt[i + 1];
                int c = rt[j], d = rt[j + 1];

                double delta = distMat[a][c] + distMat[b][d]
                             - distMat[a][b] - distMat[c][d];

                if (delta < -1e-12) {
                    reverse(rt.begin() + (i + 1), rt.begin() + (j + 1));
                    improved = true;
                }
            }
        }
    }
}

/* ================= Game: Feasible Nash Best-Responses ================= */
class mTSPGame {
private:
    int K;          // players
    int DEPOT;      // depot index
    mt19937& gen;

    vector<vector<int>> routes;     // routes[p] = {DEPOT, ..., DEPOT}
    vector<int> cityOwner;          // cityOwner[city] = player
    vector<double> playerRouteCost; // pure route cost

    int minCitiesPerPlayer;
    double lambdaBalance;

    int load(int p) const { return (int)routes[p].size() - 2; }
    double avgLoad() const { return (double)(N - 1) / (double)K; }

    double utility(int p) const {
        double bal = fabs(load(p) - avgLoad());
        return playerRouteCost[p] + lambdaBalance * bal;
    }

    bool checkFeasibleOnce() const {
        vector<int> seen(N, 0);
        seen[DEPOT] = 1;

        for (int p = 0; p < K; p++) {
            if (routes[p].front() != DEPOT || routes[p].back() != DEPOT) return false;
            for (int i = 1; i < (int)routes[p].size() - 1; i++) {
                int c = routes[p][i];
                if (c == DEPOT) return false;
                seen[c]++;
                if (cityOwner[c] != p) return false;
            }
        }

        for (int c = 0; c < N; c++) {
            if (c == DEPOT) continue;
            if (seen[c] != 1) return false; // each city exactly once
        }
        return true;
    }

    void recomputePlayerRouteCosts() {
        for (int p = 0; p < K; p++) playerRouteCost[p] = routeCost(routes[p]);
    }

    void removeCityFromRoute(int p, int c) {
        auto& rt = routes[p];
        for (int i = 1; i < (int)rt.size() - 1; i++) {
            if (rt[i] == c) {
                rt.erase(rt.begin() + i);
                return;
            }
        }
        cerr << "Internal error: city not found in owner's route.\n";
        exit(1);
    }

    void insertCityBest(int p, int c) {
        auto& rt = routes[p];
        int bestPos = 1;
        double bestDelta = numeric_limits<double>::max();

        for (int pos = 1; pos < (int)rt.size(); pos++) {
            int a = rt[pos - 1];
            int b = rt[pos];
            double delta = distMat[a][c] + distMat[c][b] - distMat[a][b];
            if (delta < bestDelta) {
                bestDelta = delta;
                bestPos = pos;
            }
        }
        rt.insert(rt.begin() + bestPos, c);
    }

    void localOptimize(int p) {
        twoOptRoute(routes[p]);
        playerRouteCost[p] = routeCost(routes[p]);
    }

    // Best unilateral action for player p: MOVE or SWAP.
    // If none improves utility(p), player is best-responding.
    bool bestResponse(int player) {
        double baseU = utility(player);

        struct Action {
            int type; // 0=none, 1=move, 2=swap
            int other;
            int cityFromOther;
            int cityFromPlayer;
            double newU;
        } best{0, -1, -1, -1, baseU};

        vector<int> myCities;
        for (int i = 1; i < (int)routes[player].size() - 1; i++)
            myCities.push_back(routes[player][i]);

        for (int other = 0; other < K; other++) {
            if (other == player) continue;

            vector<int> otherCities;
            for (int i = 1; i < (int)routes[other].size() - 1; i++)
                otherCities.push_back(routes[other][i]);

            // ---- MOVE: take one city from other ----
            if ((int)otherCities.size() > minCitiesPerPlayer) {
                for (int c : otherCities) {
                    vector<int> rtP = routes[player];
                    vector<int> rtO = routes[other];

                    // remove c from rtO
                    for (int i = 1; i < (int)rtO.size() - 1; i++) {
                        if (rtO[i] == c) { rtO.erase(rtO.begin() + i); break; }
                    }

                    // insert c into rtP at best position
                    int bestPos = 1;
                    double bestDelta = numeric_limits<double>::max();
                    for (int pos = 1; pos < (int)rtP.size(); pos++) {
                        int a = rtP[pos - 1], b = rtP[pos];
                        double delta = distMat[a][c] + distMat[c][b] - distMat[a][b];
                        if (delta < bestDelta) { bestDelta = delta; bestPos = pos; }
                    }
                    rtP.insert(rtP.begin() + bestPos, c);

                    twoOptRoute(rtP);
                    twoOptRoute(rtO);

                    double newCostP = routeCost(rtP);
                    double newLoadP = (double)((int)rtP.size() - 2);
                    double newU = newCostP + lambdaBalance * fabs(newLoadP - avgLoad());

                    if (newU < best.newU - 1e-10) {
                        best = {1, other, c, -1, newU};
                    }
                }
            }

            // ---- SWAP: swap one of my cities with one of other's cities ----
            if (!myCities.empty() && !otherCities.empty()) {
                for (int cMine : myCities) {
                    for (int cOther : otherCities) {
                        vector<int> rtP = routes[player];
                        vector<int> rtO = routes[other];

                        // remove
                        for (int i = 1; i < (int)rtP.size() - 1; i++) {
                            if (rtP[i] == cMine) { rtP.erase(rtP.begin() + i); break; }
                        }
                        for (int i = 1; i < (int)rtO.size() - 1; i++) {
                            if (rtO[i] == cOther) { rtO.erase(rtO.begin() + i); break; }
                        }

                        auto insertBest = [&](vector<int>& rt, int c) {
                            int bestPos = 1;
                            double bestDelta = numeric_limits<double>::max();
                            for (int pos = 1; pos < (int)rt.size(); pos++) {
                                int a = rt[pos - 1], b = rt[pos];
                                double delta = distMat[a][c] + distMat[c][b] - distMat[a][b];
                                if (delta < bestDelta) { bestDelta = delta; bestPos = pos; }
                            }
                            rt.insert(rt.begin() + bestPos, c);
                        };

                        insertBest(rtP, cOther);
                        insertBest(rtO, cMine);

                        twoOptRoute(rtP);
                        twoOptRoute(rtO);

                        double newCostP = routeCost(rtP);
                        double newLoadP = (double)((int)rtP.size() - 2);
                        double newU = newCostP + lambdaBalance * fabs(newLoadP - avgLoad());

                        if (newU < best.newU - 1e-10) {
                            best = {2, other, cOther, cMine, newU};
                        }
                    }
                }
            }
        }

        if (best.type == 0) return false; // player cannot improve => best-responding

        // Apply the best action to global state, maintaining unique ownership
        if (best.type == 1) { // MOVE
            int other = best.other;
            int c = best.cityFromOther;

            if (load(other) <= minCitiesPerPlayer) return false;

            removeCityFromRoute(other, c);
            cityOwner[c] = player;
            insertCityBest(player, c);

            localOptimize(player);
            localOptimize(other);
        } else if (best.type == 2) { // SWAP
            int other = best.other;
            int cOther = best.cityFromOther;
            int cMine  = best.cityFromPlayer;

            removeCityFromRoute(player, cMine);
            removeCityFromRoute(other, cOther);

            cityOwner[cMine]  = other;
            cityOwner[cOther] = player;

            insertCityBest(player, cOther);
            insertCityBest(other, cMine);

            localOptimize(player);
            localOptimize(other);
        }

        return true;
    }

public:
    mTSPGame(int numPlayers, int depot, mt19937& rng,
             int minCitiesEach = 1, double lambdaBal = 500.0)
        : K(numPlayers), DEPOT(depot), gen(rng),
          minCitiesPerPlayer(minCitiesEach), lambdaBalance(lambdaBal) {
        routes.assign(K, {});
        cityOwner.assign(N, -1);
        playerRouteCost.assign(K, 0.0);
        cityOwner[DEPOT] = -1;
    }

    void initializeRandomBalanced() {
        vector<int> unassigned;
        unassigned.reserve(N - 1);
        for (int i = 0; i < N; i++) if (i != DEPOT) unassigned.push_back(i);

        shuffle(unassigned.begin(), unassigned.end(), gen);

        for (int k = 0; k < K; k++) routes[k] = {DEPOT, DEPOT};

        // round-robin gives each player cities => balanced start
        for (int idx = 0; idx < (int)unassigned.size(); idx++) {
            int p = idx % K;
            int c = unassigned[idx];
            routes[p].insert(routes[p].end() - 1, c);
            cityOwner[c] = p;
        }

        for (int p = 0; p < K; p++) twoOptRoute(routes[p]);
        recomputePlayerRouteCosts();

        if (!checkFeasibleOnce()) {
            cerr << "Initialization produced infeasible solution.\n";
            exit(1);
        }
    }

    // One sweep of best responses. Returns true if Nash reached (no one changed).
    bool findNashEquilibriumStep() {
        bool anyChange = false;
        for (int p = 0; p < K; p++) {
            bool changed = bestResponse(p);
            if (changed) anyChange = true;
        }
        if (!checkFeasibleOnce()) {
            cerr << "Infeasible after best-response step.\n";
            exit(1);
        }
        return !anyChange;
    }

    // Solve for a LOCAL Nash equilibrium under MOVE/SWAP actions
    void solveNashEquilibrium(int maxIterations = 500) {
        for (int iter = 0; iter < maxIterations; iter++) {
            bool eq = findNashEquilibriumStep();

            if (iter % 30 == 0) {
                for (int p = 0; p < K; p++) localOptimize(p);
            }

            if (iter % 50 == 0) {
                cout << "Iter " << iter
                     << " | Total Cost: " << totalCost(routes)
                     << " | Loads: ";
                for (int p = 0; p < K; p++) cout << load(p) << " ";
                cout << " | PureCosts: ";
                for (int p = 0; p < K; p++) cout << playerRouteCost[p] << " ";
                cout << "\n";
            }

            if (eq) {
                cout << "*** Nash equilibrium reached at iteration " << iter << " ***\n";
                break;
            }
        }
        for (int p = 0; p < K; p++) localOptimize(p);
    }

    vector<vector<int>> getRoutes() const { return routes; }
    double getTotalCost() const { return totalCost(routes); }
    vector<double> getPurePlayerCosts() const { return playerRouteCost; }
    int getDepot() const { return DEPOT; }

    double calculateFairnessIndexJain() const {
        double sum = accumulate(playerRouteCost.begin(), playerRouteCost.end(), 0.0);
        double sumSq = 0.0;
        for (double c : playerRouteCost) sumSq += c * c;
        if (sumSq <= 1e-18) return 1.0;
        return (sum * sum) / (K * sumSq);
    }
};

int main() {
    // Read the TSP file
    readTSPLIB("eil51.tsp");
    
    // Random number generation
    random_device rd;
    mt19937 gen(rd());
    uniform_int_distribution<> depotDist(0, N - 1);

    const int K = 3;  // Number of salesmen
    const int TOTAL_TRIALS = 500;  // Total random trials (depot + initialization)
    
    double globalBestCost = 1e18;
    vector<vector<int>> globalBestRoutes;
    int globalBestDepot = -1;
    double globalBestFairness = 0.0;
    double globalBestInitCost = 0.0;
    double globalBestImprovement = 0.0;

    cout << "=== mTSP Game with RANDOM DEPOT SELECTION ===\n";
    cout << "Players (salesmen): " << K << "\n";
    cout << "Cities: " << N << "\n";
    cout << "Total random trials: " << TOTAL_TRIALS << "\n\n";

    auto startTime = chrono::high_resolution_clock::now();

    for (int trial = 1; trial <= TOTAL_TRIALS; trial++) {
        // Randomly select depot for this trial
        int DEPOT = depotDist(gen);
        
        // Tune lambdaBalance if you want more/less balancing pressure
        mTSPGame game(K, DEPOT, gen, /*minCitiesEach*/ 1, /*lambdaBalance*/ 500.0);
        game.initializeRandomBalanced();

        double initialCost = game.getTotalCost();
        auto initCosts = game.getPurePlayerCosts();

        // Progress indicator
        if (trial % 10 == 0 || trial == 1) {
            cout << "\n[" << trial << "/" << TOTAL_TRIALS << "] Testing Depot " << (DEPOT + 1) 
                 << " | Initial Cost: " << initialCost << "\n";
        }

        // Nash search
        game.solveNashEquilibrium(300);  // Slightly fewer iterations for speed

        double finalCost = game.getTotalCost();
        double improvement = ((initialCost - finalCost) / initialCost * 100.0);
        double fairness = game.calculateFairnessIndexJain();

        // Update global best if improved
        if (finalCost < globalBestCost) {
            globalBestCost = finalCost;
            globalBestRoutes = game.getRoutes();
            globalBestDepot = DEPOT;
            globalBestFairness = fairness;
            globalBestInitCost = initialCost;
            globalBestImprovement = improvement;

            cout << "\n*** NEW GLOBAL BEST found in trial " << trial << " ***\n";
            cout << "Depot: " << (DEPOT + 1) << "\n";
            cout << "Initial Cost: " << initialCost << "\n";
            cout << "Final Cost: " << finalCost << "\n";
            cout << "Improvement: " << improvement << "%\n";
            cout << "Fairness: " << fairness << "\n";
        }
    }

    auto endTime = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::seconds>(endTime - startTime);

    cout << "\n\n==================================================\n";
    cout << "FINAL RESULTS - BEST SOLUTION OVER " << TOTAL_TRIALS << " RANDOM TRIALS\n";
    cout << "==================================================\n";
    cout << "Execution time: " << duration.count() << " seconds\n\n";
    
    cout << "Best Depot: " << (globalBestDepot + 1) << "\n";
    cout << "Initial Cost: " << globalBestInitCost << "\n";
    cout << "Final Cost: " << globalBestCost << "\n";
    cout << "Total Improvement: " << globalBestImprovement << "%\n";
    cout << "Fairness Index (Jain): " << globalBestFairness << "\n";
    cout << "Number of salesmen: " << K << "\n";
    cout << "Total cities: " << N << "\n";

    cout << "\nBest Routes Found:\n";
    cout << "==================\n";
    for (int k = 0; k < K; k++) {
        cout << "\nSalesman " << (k + 1) << " (" << (int)globalBestRoutes[k].size() - 2 << " cities):\n";
        cout << "  Path: ";
        for (int v : globalBestRoutes[k]) cout << (v + 1) << " ";
        cout << "\n  Cost: " << routeCost(globalBestRoutes[k]) << "\n";
    }

    cout << "\nTotal Cost (all salesmen): " << globalBestCost << "\n";
    
    // Calculate and display load balance
    cout << "\nLoad Distribution:\n";
    for (int k = 0; k < K; k++) {
        cout << "  Salesman " << (k + 1) << ": " << (int)globalBestRoutes[k].size() - 2 << " cities\n";
    }

    return 0;
}