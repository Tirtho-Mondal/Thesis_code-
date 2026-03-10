// Multi-Depot mTSP as a Game-Theoretic Potential-Improvement Solver
// -----------------------------------------------------
// Enhanced version supporting multiple depots with:
// 1) Each salesman starts from a different depot
// 2) Bilateral consent for city transfers
// 3) Potential-guided acceptance
// 4) Inter-depot city trading
//
// Build: g++ -O2 -std=c++17 mtsp_multi_depot_game.cpp -o mtsp_multi_depot_game
// Run:   ./mtsp_multi_depot_game tst11.tsp 3 50 500 1 600 1
// Args:  <file> <K> <runs> <lambda> <minCitiesEach> <maxIter> <enable3cycle(0/1)>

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
#include <map>
#include <set>

using namespace std;

struct City { double x, y; };

static int N = 0;
static vector<City> cities;
static vector<vector<double>> distMat;

static double euclid(const City& a, const City& b) {
    return hypot(a.x - b.x, a.y - b.y);
}

static void readTSPLIB(const string& file) {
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

    distMat.assign(N, vector<double>(N, 0.0));
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            distMat[i][j] = euclid(cities[i], cities[j]);
}

static double routeCost(const vector<int>& route) {
    double total = 0.0;
    for (int i = 0; i + 1 < (int)route.size(); i++)
        total += distMat[route[i]][route[i + 1]];
    return total;
}

static double totalCost(const vector<vector<int>>& routes) {
    double total = 0.0;
    for (auto& rt : routes) total += routeCost(rt);
    return total;
}

/* ================= 2-opt ================= */
static void twoOptRoute(vector<int>& rt) {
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

/* ================= Multi-Depot mTSP with Game Theory ================= */
class MultiDepotMTSPGame {
private:
    int K;                          // number of salesmen
    vector<int> depots;              // depot for each salesman
    mt19937& gen;

    vector<vector<int>> routes;      // routes[p] = {depot[p], ..., depot[p]}
    vector<int> cityOwner;           // owner for each city (depots owner = -1)
    vector<double> playerRouteCost;  // cached route costs
    
    // For multi-depot, each salesman has their own depot
    vector<int> salesmanDepot;        // depot index for each salesman

    int minCitiesPerPlayer;
    double lambdaBalance;
    bool enable3cycle;

    int load(int p) const { return (int)routes[p].size() - 2; }
    double avgLoad() const { return (double)(N - K) / (double)K; } // N - K because K depots are excluded

    double utilityBy(const vector<int>& rt, double rtCost, int pLoad) const {
        double bal = fabs((double)pLoad - avgLoad());
        return rtCost + lambdaBalance * bal;
    }

    double utility(int p) const {
        return utilityBy(routes[p], playerRouteCost[p], load(p));
    }

    double potential() const {
        double sumCost = accumulate(playerRouteCost.begin(), playerRouteCost.end(), 0.0);
        double sumImb = 0.0;
        for (int p = 0; p < K; p++) sumImb += fabs(load(p) - avgLoad());
        return sumCost + lambdaBalance * sumImb;
    }

    bool checkFeasibleOnce() const {
        vector<int> seen(N, 0);
        
        // Mark all depots as seen
        for (int d : depots) {
            seen[d] = 1;
        }

        for (int p = 0; p < K; p++) {
            if (routes[p].front() != depots[p] || routes[p].back() != depots[p]) return false;
            for (int i = 1; i < (int)routes[p].size() - 1; i++) {
                int c = routes[p][i];
                if (find(depots.begin(), depots.end(), c) != depots.end()) return false; // city can't be a depot
                seen[c]++;
                if (cityOwner[c] != p) return false;
            }
        }
        
        for (int c = 0; c < N; c++) {
            if (find(depots.begin(), depots.end(), c) != depots.end()) continue; // skip depots
            if (seen[c] != 1) return false;
        }
        return true;
    }

    void recomputePlayerRouteCosts() {
        for (int p = 0; p < K; p++) playerRouteCost[p] = routeCost(routes[p]);
    }

    void localOptimize(int p) {
        twoOptRoute(routes[p]);
        playerRouteCost[p] = routeCost(routes[p]);
    }

    static void eraseCity(vector<int>& rt, int c) {
        for (int i = 1; i < (int)rt.size() - 1; i++) {
            if (rt[i] == c) { 
                rt.erase(rt.begin() + i); 
                return; 
            }
        }
    }

    int bestInsertPos(const vector<int>& rt, int c, int player) const {
        int bestPos = 1;
        double bestDelta = numeric_limits<double>::max();
        int depot = depots[player];
        
        for (int pos = 1; pos < (int)rt.size(); pos++) {
            int a = rt[pos - 1], b = rt[pos];
            // Ensure we don't insert next to wrong depot? No, any position is fine
            double delta = distMat[a][c] + distMat[c][b] - distMat[a][b];
            if (delta < bestDelta) { 
                bestDelta = delta; 
                bestPos = pos; 
            }
        }
        return bestPos;
    }

    void insertBest(vector<int>& rt, int c, int player) {
        int pos = bestInsertPos(rt, c, player);
        rt.insert(rt.begin() + pos, c);
    }

    struct MoveEval {
        int type = 0;  // 0 none, 1 MOVE, 2 SWAP, 3 CYCLE3
        int a=-1,b=-1,c=-1;     // players involved
        int x=-1,y=-1,z=-1;     // cities involved
        double newPotential = numeric_limits<double>::infinity();
        double ua=0, ub=0, uc=0;
    };

    bool acceptMoveIfConsented(double oldPot,
                              int a, double oldUa, double newUa,
                              int b, double oldUb, double newUb,
                              double newPot) const {
        if (newPot >= oldPot - 1e-12) return false;
        if (!(newUa < oldUa - 1e-12)) return false;
        if (!(newUb <= oldUb + 1e-12)) return false;
        return true;
    }

    bool acceptSwapIfConsented(double oldPot,
                              double oldUa, double newUa,
                              double oldUb, double newUb,
                              double newPot) const {
        if (newPot >= oldPot - 1e-12) return false;
        if (newUa > oldUa + 1e-12) return false;
        if (newUb > oldUb + 1e-12) return false;
        if (!(newUa < oldUa - 1e-12 || newUb < oldUb - 1e-12)) return false;
        return true;
    }

    bool acceptCycle3IfConsented(double oldPot,
                                 double oldUa, double newUa,
                                 double oldUb, double newUb,
                                 double oldUc, double newUc,
                                 double newPot) const {
        if (newPot >= oldPot - 1e-12) return false;
        if (newUa > oldUa + 1e-12) return false;
        if (newUb > oldUb + 1e-12) return false;
        if (newUc > oldUc + 1e-12) return false;
        if (!(newUa < oldUa - 1e-12 || newUb < oldUb - 1e-12 || newUc < oldUc - 1e-12)) return false;
        return true;
    }

    MoveEval findBestAction() {
        const double oldPot = potential();
        MoveEval best;

        vector<double> oldU(K);
        for (int p = 0; p < K; p++) oldU[p] = utility(p);

        auto computeNewPotentialFromChanges = [&](const vector<int>& ps,
                                                 const vector<double>& newCosts,
                                                 const vector<int>& newLoads) {
            double sumCost = accumulate(playerRouteCost.begin(), playerRouteCost.end(), 0.0);
            double sumImb = 0.0;
            for (int p = 0; p < K; p++) sumImb += fabs(load(p) - avgLoad());

            for (int i = 0; i < (int)ps.size(); i++) {
                int p = ps[i];
                sumCost -= playerRouteCost[p];
                sumCost += newCosts[i];

                sumImb -= fabs(load(p) - avgLoad());
                sumImb += fabs((double)newLoads[i] - avgLoad());
            }
            return sumCost + lambdaBalance * sumImb;
        };

        vector<vector<int>> citiesOf(K);
        for (int p = 0; p < K; p++) {
            for (int i = 1; i < (int)routes[p].size() - 1; i++)
                citiesOf[p].push_back(routes[p][i]);
        }

        // ---------------- MOVE (a takes city x from b) ----------------
        for (int a = 0; a < K; a++) {
            for (int b = 0; b < K; b++) if (b != a) {
                if ((int)citiesOf[b].size() <= minCitiesPerPlayer) continue;

                for (int x : citiesOf[b]) {
                    vector<int> rtA = routes[a];
                    vector<int> rtB = routes[b];

                    eraseCity(rtB, x);
                    insertBest(rtA, x, a);

                    twoOptRoute(rtA);
                    twoOptRoute(rtB);

                    double costA = routeCost(rtA);
                    double costB = routeCost(rtB);
                    int loadA = (int)rtA.size() - 2;
                    int loadB = (int)rtB.size() - 2;

                    double newUa = utilityBy(rtA, costA, loadA);
                    double newUb = utilityBy(rtB, costB, loadB);

                    double newPot = computeNewPotentialFromChanges(
                        {a,b},
                        {costA,costB},
                        {loadA,loadB}
                    );

                    if (acceptMoveIfConsented(oldPot, a, oldU[a], newUa, b, oldU[b], newUb, newPot)) {
                        if (newPot < best.newPotential - 1e-12) {
                            best.type = 1;
                            best.a = a; best.b = b; best.x = x;
                            best.newPotential = newPot;
                            best.ua = newUa; best.ub = newUb;
                        }
                    }
                }
            }
        }

        // ---------------- SWAP (swap x in a with y in b) ----------------
        for (int a = 0; a < K; a++) {
            if (citiesOf[a].empty()) continue;
            for (int b = a + 1; b < K; b++) {
                if (citiesOf[b].empty()) continue;

                for (int x : citiesOf[a]) {
                    for (int y : citiesOf[b]) {
                        vector<int> rtA = routes[a];
                        vector<int> rtB = routes[b];

                        eraseCity(rtA, x);
                        eraseCity(rtB, y);
                        insertBest(rtA, y, a);
                        insertBest(rtB, x, b);

                        twoOptRoute(rtA);
                        twoOptRoute(rtB);

                        double costA = routeCost(rtA);
                        double costB = routeCost(rtB);
                        int loadA = (int)rtA.size() - 2;
                        int loadB = (int)rtB.size() - 2;

                        double newUa = utilityBy(rtA, costA, loadA);
                        double newUb = utilityBy(rtB, costB, loadB);

                        double newPot = computeNewPotentialFromChanges(
                            {a,b},
                            {costA,costB},
                            {loadA,loadB}
                        );

                        if (acceptSwapIfConsented(oldPot, oldU[a], newUa, oldU[b], newUb, newPot)) {
                            if (newPot < best.newPotential - 1e-12) {
                                best.type = 2;
                                best.a = a; best.b = b; best.x = x; best.y = y;
                                best.newPotential = newPot;
                                best.ua = newUa; best.ub = newUb;
                            }
                        }
                    }
                }
            }
        }

        // ---------------- 3-CYCLE with sampling for efficiency ----------------
        if (enable3cycle && K >= 3) {
            for (int a = 0; a < K; a++) {
                if (citiesOf[a].empty()) continue;
                for (int b = 0; b < K; b++) if (b != a) {
                    if (citiesOf[b].empty()) continue;
                    for (int c = 0; c < K; c++) if (c != a && c != b) {
                        if (citiesOf[c].empty()) continue;

                        int sampleA = (int)citiesOf[a].size();
                        int sampleB = (int)citiesOf[b].size();
                        int sampleC = (int)citiesOf[c].size();

                        int capA = min(sampleA, 8);
                        int capB = min(sampleB, 8);
                        int capC = min(sampleC, 8);

                        uniform_int_distribution<int> da(0, sampleA - 1);
                        uniform_int_distribution<int> db(0, sampleB - 1);
                        uniform_int_distribution<int> dc(0, sampleC - 1);

                        for (int ia = 0; ia < capA; ia++) {
                            int x = citiesOf[a][da(gen)];
                            for (int ib = 0; ib < capB; ib++) {
                                int y = citiesOf[b][db(gen)];
                                for (int ic = 0; ic < capC; ic++) {
                                    int z = citiesOf[c][dc(gen)];

                                    vector<int> rtA = routes[a];
                                    vector<int> rtB = routes[b];
                                    vector<int> rtC = routes[c];

                                    eraseCity(rtA, x);
                                    eraseCity(rtB, y);
                                    eraseCity(rtC, z);

                                    insertBest(rtB, x, b);
                                    insertBest(rtC, y, c);
                                    insertBest(rtA, z, a);

                                    twoOptRoute(rtA);
                                    twoOptRoute(rtB);
                                    twoOptRoute(rtC);

                                    double costA = routeCost(rtA);
                                    double costB = routeCost(rtB);
                                    double costC = routeCost(rtC);

                                    int loadA = (int)rtA.size() - 2;
                                    int loadB = (int)rtB.size() - 2;
                                    int loadC = (int)rtC.size() - 2;

                                    double newUa = utilityBy(rtA, costA, loadA);
                                    double newUb = utilityBy(rtB, costB, loadB);
                                    double newUc = utilityBy(rtC, costC, loadC);

                                    double newPot = computeNewPotentialFromChanges(
                                        {a,b,c},
                                        {costA,costB,costC},
                                        {loadA,loadB,loadC}
                                    );

                                    if (acceptCycle3IfConsented(oldPot,
                                                               oldU[a], newUa,
                                                               oldU[b], newUb,
                                                               oldU[c], newUc,
                                                               newPot)) {
                                        if (newPot < best.newPotential - 1e-12) {
                                            best.type = 3;
                                            best.a = a; best.b = b; best.c = c;
                                            best.x = x; best.y = y; best.z = z;
                                            best.newPotential = newPot;
                                            best.ua = newUa; best.ub = newUb; best.uc = newUc;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        return best;
    }

    void applyAction(const MoveEval& act) {
        if (act.type == 1) {
            int a = act.a, b = act.b, x = act.x;

            if (load(b) <= minCitiesPerPlayer) return;

            eraseCity(routes[b], x);
            cityOwner[x] = a;
            insertBest(routes[a], x, a);

            localOptimize(a);
            localOptimize(b);
        } else if (act.type == 2) {
            int a = act.a, b = act.b, x = act.x, y = act.y;

            eraseCity(routes[a], x);
            eraseCity(routes[b], y);

            cityOwner[x] = b;
            cityOwner[y] = a;

            insertBest(routes[a], y, a);
            insertBest(routes[b], x, b);

            localOptimize(a);
            localOptimize(b);
        } else if (act.type == 3) {
            int a = act.a, b = act.b, c = act.c;
            int x = act.x, y = act.y, z = act.z;

            eraseCity(routes[a], x);
            eraseCity(routes[b], y);
            eraseCity(routes[c], z);

            cityOwner[x] = b;
            cityOwner[y] = c;
            cityOwner[z] = a;

            insertBest(routes[b], x, b);
            insertBest(routes[c], y, c);
            insertBest(routes[a], z, a);

            localOptimize(a);
            localOptimize(b);
            localOptimize(c);
        }
    }

public:
    MultiDepotMTSPGame(int numPlayers, const vector<int>& depotIndices, mt19937& rng,
                      int minCitiesEach, double lambdaBal, bool enable3)
        : K(numPlayers), depots(depotIndices), gen(rng),
          minCitiesPerPlayer(minCitiesEach), lambdaBalance(lambdaBal),
          enable3cycle(enable3) {
        routes.assign(K, {});
        cityOwner.assign(N, -1);
        playerRouteCost.assign(K, 0.0);
        
        // Mark depots as owned by -1 (no player)
        for (int d : depots) {
            cityOwner[d] = -1;
        }
    }

    void initializeRandomBalanced() {
        vector<int> unassigned;
        unassigned.reserve(N - K);
        for (int i = 0; i < N; i++) {
            if (find(depots.begin(), depots.end(), i) == depots.end()) {
                unassigned.push_back(i);
            }
        }

        shuffle(unassigned.begin(), unassigned.end(), gen);

        // Initialize each route with its depot at both ends
        for (int k = 0; k < K; k++) {
            routes[k] = {depots[k], depots[k]};
        }

        // Assign cities round-robin
        for (int idx = 0; idx < (int)unassigned.size(); idx++) {
            int p = idx % K;
            int c = unassigned[idx];
            // Insert at best position
            int pos = bestInsertPos(routes[p], c, p);
            routes[p].insert(routes[p].begin() + pos, c);
            cityOwner[c] = p;
        }

        // Optimize each route
        for (int p = 0; p < K; p++) {
            twoOptRoute(routes[p]);
        }
        recomputePlayerRouteCosts();

        if (!checkFeasibleOnce()) {
            cerr << "Initialization produced infeasible solution.\n";
            // Print debug info
            cout << "Depots: ";
            for (int d : depots) cout << d << " ";
            cout << "\n";
            for (int p = 0; p < K; p++) {
                cout << "Route " << p << ": ";
                for (int v : routes[p]) cout << v << " ";
                cout << "\n";
            }
            exit(1);
        }
    }

    void solveEquilibrium(int maxIterations) {
        for (int iter = 0; iter < maxIterations; iter++) {
            double pot0 = potential();
            MoveEval best = findBestAction();

            if (best.type == 0 || !(best.newPotential < pot0 - 1e-12)) {
                break;
            }

            applyAction(best);

            if (!checkFeasibleOnce()) {
                cerr << "Infeasible after applying action.\n";
                exit(1);
            }

            if (iter % 50 == 0) {
                cout << "Iter " << iter
                     << " | Potential: " << potential()
                     << " | TotalCost: " << totalCost(routes)
                     << " | Loads: ";
                for (int p = 0; p < K; p++) cout << load(p) << " ";
                cout << "\n";
            }
        }

        for (int p = 0; p < K; p++) localOptimize(p);
    }

    vector<vector<int>> getRoutes() const { return routes; }
    double getTotalCost() const { return totalCost(routes); }
    vector<double> getPurePlayerCosts() const { return playerRouteCost; }

    double calculateFairnessIndexJain() const {
        double sum = accumulate(playerRouteCost.begin(), playerRouteCost.end(), 0.0);
        double sumSq = 0.0;
        for (double c : playerRouteCost) sumSq += c * c;
        if (sumSq <= 1e-18) return 1.0;
        return (sum * sum) / (K * sumSq);
    }
    
    vector<int> getLoads() const {
        vector<int> loads(K);
        for (int p = 0; p < K; p++) loads[p] = load(p);
        return loads;
    }
};

// Function to generate different depot configurations
vector<vector<int>> generateDepotCombinations(int N, int K, int maxCombos) {
    vector<vector<int>> combinations;
    vector<int> indices(N);
    iota(indices.begin(), indices.end(), 0);
    
    random_device rd;
    mt19937 g(rd());
    
    for (int i = 0; i < maxCombos; i++) {
        shuffle(indices.begin(), indices.end(), g);
        vector<int> depots(indices.begin(), indices.begin() + K);
        sort(depots.begin(), depots.end());
        
        // Check if unique
        bool unique = true;
        for (const auto& combo : combinations) {
            if (combo == depots) {
                unique = false;
                break;
            }
        }
        
        if (unique) {
            combinations.push_back(depots);
        }
    }
    
    return combinations;
}

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    string file = "eil51.tsp";
    int K = 3;
    int RUNS_PER_CONFIG = 50;
    double lambdaBal = 500.0;
    int minCitiesEach = 1;
    int maxIter = 600;
    bool enable3cycle = true;
    int MAX_DEPOT_COMBOS = 20;  // Maximum number of depot configurations to try

    if (argc >= 2) file = argv[1];
    if (argc >= 3) K = stoi(argv[2]);
    if (argc >= 4) RUNS_PER_CONFIG = stoi(argv[3]);
    if (argc >= 5) lambdaBal = stod(argv[4]);
    if (argc >= 6) minCitiesEach = stoi(argv[5]);
    if (argc >= 7) maxIter = stoi(argv[6]);
    if (argc >= 8) enable3cycle = (stoi(argv[7]) != 0);
    if (argc >= 9) MAX_DEPOT_COMBOS = stoi(argv[8]);

    readTSPLIB(file);
    
    if (K > N) {
        cerr << "Error: Number of salesmen (K) cannot exceed number of cities (N)\n";
        return 1;
    }
    
    mt19937 gen(random_device{}());

    // Generate different depot configurations
    vector<vector<int>> depotCombos = generateDepotCombinations(N, K, MAX_DEPOT_COMBOS);
    
    cout << "=== Multi-Depot mTSP Potential Game (Consent + Potential Improvement) ===\n";
    cout << "File: " << file << "\n";
    cout << "Salesmen: " << K << "\n";
    cout << "Cities: " << N << "\n";
    cout << "lambda: " << lambdaBal << " | minCitiesEach: " << minCitiesEach
         << " | maxIter: " << maxIter
         << " | 3-cycle: " << (enable3cycle ? "ON" : "OFF") << "\n";
    cout << "Testing " << depotCombos.size() << " depot configurations\n\n";

    double globalBestCost = 1e18;
    vector<vector<int>> globalBestRoutes;
    vector<int> globalBestDepots;
    double globalBestFairness = 0.0;
    vector<int> globalBestLoads;

    for (size_t config = 0; config < depotCombos.size(); config++) {
        const auto& depots = depotCombos[config];
        
        cout << "\n========================================\n";
        cout << "Testing Depot Configuration " << (config + 1) << "/" << depotCombos.size() << "\n";
        cout << "Depots: ";
        for (int d : depots) cout << (d + 1) << " ";
        cout << "\n========================================\n";

        double configBestCost = 1e18;
        vector<vector<int>> configBestRoutes;
        double configBestFairness = 0.0;
        vector<int> configBestLoads;

        for (int run = 1; run <= RUNS_PER_CONFIG; run++) {
            MultiDepotMTSPGame game(K, depots, gen, minCitiesEach, lambdaBal, enable3cycle);
            game.initializeRandomBalanced();

            double initialCost = game.getTotalCost();
            auto initCosts = game.getPurePlayerCosts();
            auto initLoads = game.getLoads();

            cout << "\nRun " << run << " - Initial:\n";
            cout << "Total Cost: " << initialCost << "\n";
            cout << "Player Loads: ";
            for (int l : initLoads) cout << l << " ";
            cout << "\nPlayer Costs: ";
            for (double c : initCosts) cout << c << " ";
            cout << "\n";

            game.solveEquilibrium(maxIter);

            double finalCost = game.getTotalCost();
            auto finalCosts = game.getPurePlayerCosts();
            auto finalLoads = game.getLoads();
            double fairness = game.calculateFairnessIndexJain();

            cout << "Final (Mechanism Equilibrium):\n";
            cout << "Total Cost: " << finalCost << "\n";
            cout << "Player Loads: ";
            for (int l : finalLoads) cout << l << " ";
            cout << "\nPlayer Costs: ";
            for (double c : finalCosts) cout << c << " ";
            cout << "\n";
            cout << "Improvement: " << ((initialCost - finalCost) / initialCost * 100.0) << "%\n";
            cout << "Fairness (Jain): " << fairness << "\n";

            if (finalCost < configBestCost) {
                configBestCost = finalCost;
                configBestRoutes = game.getRoutes();
                configBestFairness = fairness;
                configBestLoads = finalLoads;
            }
        }

        cout << "\n--- Best for Depot Config " << (config + 1) << " ---\n";
        cout << "Cost: " << configBestCost << "\n";
        cout << "Fairness: " << configBestFairness << "\n";
        cout << "Loads: ";
        for (int l : configBestLoads) cout << l << " ";
        cout << "\n";

        if (configBestCost < globalBestCost) {
            globalBestCost = configBestCost;
            globalBestRoutes = configBestRoutes;
            globalBestDepots = depots;
            globalBestFairness = configBestFairness;
            globalBestLoads = configBestLoads;
        }
    }

    cout << "\n==================================================\n";
    cout << "GLOBAL BEST SOLUTION\n";
    cout << "==================================================\n";
    cout << "Depots: ";
    for (int d : globalBestDepots) cout << (d + 1) << " ";
    cout << "\n";
    cout << "Total Cost: " << globalBestCost << "\n";
    cout << "Fairness (Jain): " << globalBestFairness << "\n";
    cout << "Load Distribution: ";
    for (int l : globalBestLoads) cout << l << " ";
    cout << "\n";

    cout << "\nRoutes:\n";
    for (int k = 0; k < K; k++) {
        cout << "\nSalesman " << (k + 1) << " (Depot " << (globalBestDepots[k] + 1) 
             << ", " << (int)globalBestRoutes[k].size() - 2 << " cities):\n";
        cout << "  Path: ";
        for (int v : globalBestRoutes[k]) cout << (v + 1) << " ";
        cout << "\n  Cost: " << routeCost(globalBestRoutes[k]) << "\n";
    }

    return 0;
}