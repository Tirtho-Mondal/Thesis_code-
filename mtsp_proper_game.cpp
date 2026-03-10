// mTSP as a Game-Theoretic Potential-Improvement Solver
// -----------------------------------------------------
// What this version adds (game-theory + novelty upgrades):
// 1) "Bilateral consent" for MOVE: a city transfer is allowed only if
//      - the taker improves its utility AND
//      - the giver does not get worse (utility non-increasing)
// 2) "Potential-guided" acceptance: we also require a global potential Φ to decrease.
//      Φ = sum(routeCost_p) + lambda * sum(|load_p - avgLoad|)
//    This gives a finite-improvement property (Φ strictly decreases) -> convergence.
// 3) Optional 3-cycle trades (A->B->C->A) with the same consent + potential rule.
// 4) Still uses 2-opt to locally optimize affected routes after an accepted change.
//
// Build: g++ -O2 -std=c++17 mtsp_game.cpp -o mtsp_game
// Run:   ./mtsp_game tst11.tsp 3 50 500 1 600 1
// Args:  <file> <K> <runsPerDepot> <lambda> <minCitiesEach> <maxIter> <enable3cycle(0/1)>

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
            // Accept: "DIMENSION : 100" or "DIMENSION:100"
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

/* ================= Game (Potential + Consent) ================= */
class mTSPPotentialGame {
private:
    int K;
    int DEPOT;
    mt19937& gen;

    vector<vector<int>> routes;        // routes[p] = {DEPOT, ..., DEPOT}
    vector<int> cityOwner;             // owner for each city (DEPOT owner = -1)
    vector<double> playerRouteCost;    // cached

    int minCitiesPerPlayer;
    double lambdaBalance;
    bool enable3cycle;

    int load(int p) const { return (int)routes[p].size() - 2; }
    double avgLoad() const { return (double)(N - 1) / (double)K; }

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

    // Remove city c from route p (assumes it exists)
    static void eraseCity(vector<int>& rt, int c) {
        for (int i = 1; i < (int)rt.size() - 1; i++) {
            if (rt[i] == c) { rt.erase(rt.begin() + i); return; }
        }
    }

    // Best insertion position by delta (no 2-opt here)
    static int bestInsertPos(const vector<int>& rt, int c) {
        int bestPos = 1;
        double bestDelta = numeric_limits<double>::max();
        for (int pos = 1; pos < (int)rt.size(); pos++) {
            int a = rt[pos - 1], b = rt[pos];
            double delta = distMat[a][c] + distMat[c][b] - distMat[a][b];
            if (delta < bestDelta) { bestDelta = delta; bestPos = pos; }
        }
        return bestPos;
    }

    static void insertBest(vector<int>& rt, int c) {
        int pos = bestInsertPos(rt, c);
        rt.insert(rt.begin() + pos, c);
    }

    struct MoveEval {
        // type: 0 none, 1 MOVE, 2 SWAP, 3 CYCLE3
        int type = 0;
        int a=-1,b=-1,c=-1;     // players involved (for MOVE: a=taker, b=giver; SWAP: a,b; CYCLE3: a,b,c)
        int x=-1,y=-1,z=-1;     // cities involved (MOVE: x=city from b to a; SWAP: x from a, y from b; CYCLE3: x from a->b, y from b->c, z from c->a)
        double newPotential = numeric_limits<double>::infinity();
        // new utilities (for involved players)
        double ua=0, ub=0, uc=0;
    };

    // Consent + potential improvement check for two players
    bool acceptMoveIfConsented(double oldPot,
                              int a, double oldUa, double newUa,
                              int b, double oldUb, double newUb,
                              double newPot) const {
        // Strict decrease in potential -> guarantees convergence.
        if (newPot >= oldPot - 1e-12) return false;

        // Bilateral consent: taker improves strictly; giver not worse.
        if (!(newUa < oldUa - 1e-12)) return false;
        if (!(newUb <= oldUb + 1e-12)) return false;
        return true;
    }

    // Consent for SWAP: both not worse, at least one strictly improves.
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

    // Consent for 3-cycle: all not worse, at least one improves.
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

    // Evaluate best admissible action (MOVE/SWAP/CYCLE3) across all players.
    MoveEval findBestAction() {
        const double oldPot = potential();
        MoveEval best; // best.newPotential is inf

        // Precompute old utilities
        vector<double> oldU(K);
        for (int p = 0; p < K; p++) oldU[p] = utility(p);

        // Helper to compute potential quickly from hypothetical costs/loads for involved players
        auto computeNewPotentialFromChanges = [&](const vector<int>& ps,
                                                 const vector<double>& newCosts,
                                                 const vector<int>& newLoads) {
            // Start with old sums
            double sumCost = accumulate(playerRouteCost.begin(), playerRouteCost.end(), 0.0);
            double sumImb = 0.0;
            for (int p = 0; p < K; p++) sumImb += fabs(load(p) - avgLoad());

            // Remove old for changed players, add new
            for (int i = 0; i < (int)ps.size(); i++) {
                int p = ps[i];
                sumCost -= playerRouteCost[p];
                sumCost += newCosts[i];

                sumImb -= fabs(load(p) - avgLoad());
                sumImb += fabs((double)newLoads[i] - avgLoad());
            }
            return sumCost + lambdaBalance * sumImb;
        };

        // Collect cities per player for iteration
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
                    insertBest(rtA, x);

                    // Light local improvement before scoring (optional):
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
                        insertBest(rtA, y);
                        insertBest(rtB, x);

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

        // ---------------- 3-CYCLE (a gives x to b, b gives y to c, c gives z to a) ----------------
        if (enable3cycle && K >= 3) {
            for (int a = 0; a < K; a++) {
                if (citiesOf[a].empty()) continue;
                for (int b = 0; b < K; b++) if (b != a) {
                    if (citiesOf[b].empty()) continue;
                    for (int c = 0; c < K; c++) if (c != a && c != b) {
                        if (citiesOf[c].empty()) continue;

                        // To keep runtime reasonable, sample a few cities instead of all triples if large
                        // Here: iterate fully for small instances; for larger, randomly sample.
                        int sampleA = (int)citiesOf[a].size();
                        int sampleB = (int)citiesOf[b].size();
                        int sampleC = (int)citiesOf[c].size();

                        // Cap loops a bit
                        int capA = min(sampleA, 10);
                        int capB = min(sampleB, 10);
                        int capC = min(sampleC, 10);

                        // random indices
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

                                    // a gives x to b; b gives y to c; c gives z to a
                                    eraseCity(rtA, x);
                                    eraseCity(rtB, y);
                                    eraseCity(rtC, z);

                                    insertBest(rtB, x);
                                    insertBest(rtC, y);
                                    insertBest(rtA, z);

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
            // MOVE: a takes x from b
            int a = act.a, b = act.b, x = act.x;

            // Safety:
            if (load(b) <= minCitiesPerPlayer) return;

            eraseCity(routes[b], x);
            cityOwner[x] = a;
            insertBest(routes[a], x);

            localOptimize(a);
            localOptimize(b);
        } else if (act.type == 2) {
            // SWAP: a has x, b has y
            int a = act.a, b = act.b, x = act.x, y = act.y;

            eraseCity(routes[a], x);
            eraseCity(routes[b], y);

            cityOwner[x] = b;
            cityOwner[y] = a;

            insertBest(routes[a], y);
            insertBest(routes[b], x);

            localOptimize(a);
            localOptimize(b);
        } else if (act.type == 3) {
            // 3-cycle: a gives x to b; b gives y to c; c gives z to a
            int a = act.a, b = act.b, c = act.c;
            int x = act.x, y = act.y, z = act.z;

            eraseCity(routes[a], x);
            eraseCity(routes[b], y);
            eraseCity(routes[c], z);

            cityOwner[x] = b;
            cityOwner[y] = c;
            cityOwner[z] = a;

            insertBest(routes[b], x);
            insertBest(routes[c], y);
            insertBest(routes[a], z);

            localOptimize(a);
            localOptimize(b);
            localOptimize(c);
        }
    }

public:
    mTSPPotentialGame(int numPlayers, int depot, mt19937& rng,
                      int minCitiesEach, double lambdaBal, bool enable3)
        : K(numPlayers), DEPOT(depot), gen(rng),
          minCitiesPerPlayer(minCitiesEach), lambdaBalance(lambdaBal),
          enable3cycle(enable3) {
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

    // Solve until no improving consented action exists (local equilibrium under our mechanism)
    void solveEquilibrium(int maxIterations) {
        for (int iter = 0; iter < maxIterations; iter++) {
            double pot0 = potential();
            MoveEval best = findBestAction();

            if (best.type == 0 || !(best.newPotential < pot0 - 1e-12)) {
                // No admissible improving move -> equilibrium under (consent + potential) dynamics
                // (This is a stable outcome for the mechanism)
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
};

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    string file = "cor10.tsp";
    int K = 3; // number of salesmen/players
    int RUNS_PER_DEPOT = 50;
    double lambdaBal = 500.0;
    int minCitiesEach = 1;
    int maxIter = 600;
    bool enable3cycle = true;

    if (argc >= 2) file = argv[1];
    if (argc >= 3) K = stoi(argv[2]);
    if (argc >= 4) RUNS_PER_DEPOT = stoi(argv[3]);
    if (argc >= 5) lambdaBal = stod(argv[4]);
    if (argc >= 6) minCitiesEach = stoi(argv[5]);
    if (argc >= 7) maxIter = stoi(argv[6]);
    if (argc >= 8) enable3cycle = (stoi(argv[7]) != 0);

    readTSPLIB(file);
    mt19937 gen(random_device{}());

    double globalBestCost = 1e18;
    vector<vector<int>> globalBestRoutes;
    int globalBestDepot = -1;
    double globalBestFairness = 0.0;

    cout << "=== mTSP Potential Game (Consent + Potential Improvement) ===\n";
    cout << "File: " << file << "\n";
    cout << "Players: " << K << "\n";
    cout << "Cities: " << N << "\n";
    cout << "lambda: " << lambdaBal << " | minCitiesEach: " << minCitiesEach
         << " | maxIter: " << maxIter
         << " | 3-cycle: " << (enable3cycle ? "ON" : "OFF") << "\n\n";

    for (int DEPOT = 0; DEPOT < N; DEPOT++) {
        double depotBestCost = 1e18;
        vector<vector<int>> depotBestRoutes;
        double depotBestFairness = 0.0;

        cout << "\n===== Testing DEPOT " << (DEPOT + 1) << " =====\n";

        for (int run = 1; run <= RUNS_PER_DEPOT; run++) {
            mTSPPotentialGame game(K, DEPOT, gen, minCitiesEach, lambdaBal, enable3cycle);
            game.initializeRandomBalanced();

            double initialCost = game.getTotalCost();
            auto initCosts = game.getPurePlayerCosts();

            cout << "\nRun " << run << " - Initial:\n";
            cout << "Total Cost: " << initialCost << "\n";
            cout << "Player Costs: ";
            for (double c : initCosts) cout << c << " ";
            cout << "\n";

            game.solveEquilibrium(maxIter);

            double finalCost = game.getTotalCost();
            auto finalCosts = game.getPurePlayerCosts();
            double fairness = game.calculateFairnessIndexJain();

            cout << "Final (Mechanism Equilibrium):\n";
            cout << "Total Cost: " << finalCost << "\n";
            cout << "Player Costs: ";
            for (double c : finalCosts) cout << c << " ";
            cout << "\n";
            cout << "Improvement: " << ((initialCost - finalCost) / initialCost * 100.0) << "%\n";
            cout << "Fairness (Jain): " << fairness << "\n";

            if (finalCost < depotBestCost) {
                depotBestCost = finalCost;
                depotBestRoutes = game.getRoutes();
                depotBestFairness = fairness;
            }
        }

        cout << "\n=== Best for Depot " << (DEPOT + 1)
             << " | Cost: " << depotBestCost
             << " | Fairness: " << depotBestFairness << " ===\n";

        if (depotBestCost < globalBestCost) {
            globalBestCost = depotBestCost;
            globalBestRoutes = depotBestRoutes;
            globalBestDepot = DEPOT;
            globalBestFairness = depotBestFairness;
        }
    }

    cout << "\n==================================================\n";
    cout << "GLOBAL BEST SOLUTION (best over depots & random starts)\n";
    cout << "==================================================\n";
    cout << "Best Depot: " << (globalBestDepot + 1) << "\n";
    cout << "Total Cost: " << globalBestCost << "\n";
    cout << "Fairness (Jain): " << globalBestFairness << "\n";

    cout << "\nRoutes:\n";
    for (int k = 0; k < K; k++) {
        cout << "\nPlayer/Salesman " << (k + 1) << " (" << (int)globalBestRoutes[k].size() - 2 << " cities):\n";
        cout << "  Path: ";
        for (int v : globalBestRoutes[k]) cout << (v + 1) << " ";
        cout << "\n  Cost: " << routeCost(globalBestRoutes[k]) << "\n";
    }

    return 0;
}
