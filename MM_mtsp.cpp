// mtsp_game_mmtsp.cpp
// -------------------------------------------------------------
// M-mTSP (non-predetermined depots): each player's route is a CYCLE
// - No shared depot
// - Route is stored as a list of cities; cost includes wrap-around
// - Game-theoretic consent + strict potential decrease => convergence
// -------------------------------------------------------------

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

// Cycle cost: sum edges + wrap-around
static double cycleCost(const vector<int>& cyc) {
    int m = (int)cyc.size();
    if (m <= 1) return 0.0;
    double total = 0.0;
    for (int i = 0; i < m; i++) {
        int a = cyc[i];
        int b = cyc[(i + 1) % m];
        total += distMat[a][b];
    }
    return total;
}

static double totalCost(const vector<vector<int>>& routes) {
    double total = 0.0;
    for (auto& rt : routes) total += cycleCost(rt);
    return total;
}

/* ================= 2-opt for cycles =================
   Standard 2-opt for a cycle: reverse segment if improves.
*/
static void twoOptCycle(vector<int>& rt) {
    int m = (int)rt.size();
    if (m <= 3) return;

    bool improved = true;
    while (improved) {
        improved = false;
        // pick two edges (i->i+1) and (j->j+1) in cyclic sense
        for (int i = 0; i < m; i++) {
            int i2 = (i + 1) % m;
            for (int j = i + 2; j < m; j++) {
                int j2 = (j + 1) % m;
                // avoid adjacent edges and full reversal degeneracy
                if (i == j2) continue;

                int a = rt[i], b = rt[i2];
                int c = rt[j], d = rt[j2];

                double delta = distMat[a][c] + distMat[b][d]
                             - distMat[a][b] - distMat[c][d];
                if (delta < -1e-12) {
                    // reverse segment (i2..j) in linear indices
                    if (i2 <= j) {
                        reverse(rt.begin() + i2, rt.begin() + j + 1);
                    } else {
                        // wrap segment: rotate to make it non-wrapping
                        // rotate so i2 becomes 0
                        rotate(rt.begin(), rt.begin() + i2, rt.end());
                        // now original indices shifted; recompute
                        // After rotation, segment is [0..(j - i2 mod m)]
                        int newJ = (j - i2 + m) % m;
                        reverse(rt.begin(), rt.begin() + newJ + 1);
                    }
                    improved = true;
                    // restart to keep code simple
                    goto next_outer;
                }
            }
        }
        next_outer:;
    }
}

/* ================= Game (Potential + Consent) ================= */
class MmTSPPotentialGame {
private:
    int K;
    mt19937& gen;

    vector<vector<int>> routes;        // routes[p] = cycle cities
    vector<int> cityOwner;             // owner for each city
    vector<double> playerCost;         // cached cycle costs

    int minCitiesPerPlayer;
    double lambdaBalance;
    bool enable3cycle;

    int load(int p) const { return (int)routes[p].size(); }
    double avgLoad() const { return (double)N / (double)K; }

    double utilityBy(double cycCost, int pLoad) const {
        double bal = fabs((double)pLoad - avgLoad());
        return cycCost + lambdaBalance * bal;
    }

    double utility(int p) const {
        return utilityBy(playerCost[p], load(p));
    }

    double potential() const {
        double sumCost = accumulate(playerCost.begin(), playerCost.end(), 0.0);
        double sumImb = 0.0;
        for (int p = 0; p < K; p++) sumImb += fabs(load(p) - avgLoad());
        return sumCost + lambdaBalance * sumImb;
    }

    bool checkFeasibleOnce() const {
        vector<int> seen(N, 0);
        for (int p = 0; p < K; p++) {
            if ((int)routes[p].size() < minCitiesPerPlayer) return false;
            for (int c : routes[p]) {
                if (c < 0 || c >= N) return false;
                seen[c]++;
                if (cityOwner[c] != p) return false;
            }
        }
        for (int c = 0; c < N; c++) {
            if (seen[c] != 1) return false;
        }
        return true;
    }

    void recomputeCosts() {
        for (int p = 0; p < K; p++) playerCost[p] = cycleCost(routes[p]);
    }

    void localOptimize(int p) {
        twoOptCycle(routes[p]);
        playerCost[p] = cycleCost(routes[p]);
    }

    static void eraseCity(vector<int>& rt, int c) {
        auto it = find(rt.begin(), rt.end(), c);
        if (it != rt.end()) rt.erase(it);
    }

    // Best insertion in a cycle: choose edge (a->b) to split minimizing delta
    static int bestInsertPosCycle(const vector<int>& rt, int c) {
        int m = (int)rt.size();
        if (m == 0) return 0;
        int bestPos = 0; // insert before rt[0] == between rt[m-1] and rt[0]
        double bestDelta = numeric_limits<double>::max();

        for (int i = 0; i < m; i++) {
            int a = rt[i];
            int b = rt[(i + 1) % m];
            double delta = distMat[a][c] + distMat[c][b] - distMat[a][b];
            if (delta < bestDelta) {
                bestDelta = delta;
                bestPos = i + 1; // insert at position i+1
            }
        }
        return bestPos;
    }

    static void insertBestCycle(vector<int>& rt, int c) {
        if (rt.empty()) { rt.push_back(c); return; }
        int pos = bestInsertPosCycle(rt, c);
        rt.insert(rt.begin() + pos, c);
    }

    struct Action {
        int type = 0;          // 0 none, 1 MOVE, 2 SWAP, 3 CYCLE3
        int a=-1,b=-1,c=-1;    // players
        int x=-1,y=-1,z=-1;    // cities
        double newPot = numeric_limits<double>::infinity();
    };

    bool acceptMove(double oldPot, double oldUa, double newUa,
                    double oldUb, double newUb, double newPot) const {
        if (newPot >= oldPot - 1e-12) return false;
        if (!(newUa < oldUa - 1e-12)) return false;     // taker strictly improves
        if (!(newUb <= oldUb + 1e-12)) return false;    // giver not worse
        return true;
    }

    bool acceptSwap(double oldPot, double oldUa, double newUa,
                    double oldUb, double newUb, double newPot) const {
        if (newPot >= oldPot - 1e-12) return false;
        if (newUa > oldUa + 1e-12) return false;
        if (newUb > oldUb + 1e-12) return false;
        if (!(newUa < oldUa - 1e-12 || newUb < oldUb - 1e-12)) return false;
        return true;
    }

    bool acceptCycle3(double oldPot,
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

    Action findBestAction() {
        double oldPot = potential();

        vector<double> oldU(K);
        for (int p = 0; p < K; p++) oldU[p] = utility(p);

        auto currentSumImb = [&]() {
            double s = 0.0;
            for (int p = 0; p < K; p++) s += fabs(load(p) - avgLoad());
            return s;
        };

        double sumCost0 = accumulate(playerCost.begin(), playerCost.end(), 0.0);
        double sumImb0  = currentSumImb();

        auto newPotential2 = [&](int p1, double newCost1, int newLoad1,
                                 int p2, double newCost2, int newLoad2) {
            double sumCost = sumCost0 - playerCost[p1] - playerCost[p2] + newCost1 + newCost2;
            double sumImb  = sumImb0 - fabs(load(p1)-avgLoad()) - fabs(load(p2)-avgLoad())
                                     + fabs(newLoad1-avgLoad()) + fabs(newLoad2-avgLoad());
            return sumCost + lambdaBalance * sumImb;
        };

        auto newPotential3 = [&](int p1, double c1, int l1,
                                 int p2, double c2, int l2,
                                 int p3, double c3, int l3) {
            double sumCost = sumCost0 - playerCost[p1] - playerCost[p2] - playerCost[p3] + c1 + c2 + c3;
            double sumImb  = sumImb0 - fabs(load(p1)-avgLoad()) - fabs(load(p2)-avgLoad()) - fabs(load(p3)-avgLoad())
                                     + fabs(l1-avgLoad()) + fabs(l2-avgLoad()) + fabs(l3-avgLoad());
            return sumCost + lambdaBalance * sumImb;
        };

        vector<vector<int>> citiesOf(K);
        for (int p = 0; p < K; p++) citiesOf[p] = routes[p];

        Action best;

        // ---- MOVE: a takes x from b
        for (int a = 0; a < K; a++) {
            for (int b = 0; b < K; b++) if (b != a) {
                if (load(b) <= minCitiesPerPlayer) continue;

                for (int x : citiesOf[b]) {
                    vector<int> rtA = routes[a];
                    vector<int> rtB = routes[b];

                    eraseCity(rtB, x);
                    insertBestCycle(rtA, x);

                    twoOptCycle(rtA);
                    twoOptCycle(rtB);

                    double costA = cycleCost(rtA);
                    double costB = cycleCost(rtB);
                    int loadA = (int)rtA.size();
                    int loadB = (int)rtB.size();

                    double newUa = utilityBy(costA, loadA);
                    double newUb = utilityBy(costB, loadB);
                    double newPot = newPotential2(a,costA,loadA,b,costB,loadB);

                    if (acceptMove(oldPot, oldU[a], newUa, oldU[b], newUb, newPot)) {
                        if (newPot < best.newPot - 1e-12) {
                            best.type = 1; best.a=a; best.b=b; best.x=x; best.newPot=newPot;
                        }
                    }
                }
            }
        }

        // ---- SWAP
        for (int a = 0; a < K; a++) {
            for (int b = a+1; b < K; b++) {
                for (int x : citiesOf[a]) for (int y : citiesOf[b]) {
                    vector<int> rtA = routes[a];
                    vector<int> rtB = routes[b];

                    eraseCity(rtA, x);
                    eraseCity(rtB, y);
                    insertBestCycle(rtA, y);
                    insertBestCycle(rtB, x);

                    if ((int)rtA.size() < minCitiesPerPlayer) continue;
                    if ((int)rtB.size() < minCitiesPerPlayer) continue;

                    twoOptCycle(rtA);
                    twoOptCycle(rtB);

                    double costA = cycleCost(rtA);
                    double costB = cycleCost(rtB);
                    int loadA = (int)rtA.size();
                    int loadB = (int)rtB.size();

                    double newUa = utilityBy(costA, loadA);
                    double newUb = utilityBy(costB, loadB);
                    double newPot = newPotential2(a,costA,loadA,b,costB,loadB);

                    if (acceptSwap(oldPot, oldU[a], newUa, oldU[b], newUb, newPot)) {
                        if (newPot < best.newPot - 1e-12) {
                            best.type = 2; best.a=a; best.b=b; best.x=x; best.y=y; best.newPot=newPot;
                        }
                    }
                }
            }
        }

        // ---- 3-CYCLE
        if (enable3cycle && K >= 3) {
            uniform_int_distribution<int> pick;
            for (int a = 0; a < K; a++) for (int b = 0; b < K; b++) if (b!=a)
            for (int c = 0; c < K; c++) if (c!=a && c!=b) {

                if (citiesOf[a].empty() || citiesOf[b].empty() || citiesOf[c].empty()) continue;

                int capA = min((int)citiesOf[a].size(), 10);
                int capB = min((int)citiesOf[b].size(), 10);
                int capC = min((int)citiesOf[c].size(), 10);

                uniform_int_distribution<int> da(0, (int)citiesOf[a].size()-1);
                uniform_int_distribution<int> db(0, (int)citiesOf[b].size()-1);
                uniform_int_distribution<int> dc(0, (int)citiesOf[c].size()-1);

                for (int ia=0; ia<capA; ia++) {
                    int x = citiesOf[a][da(gen)];
                    for (int ib=0; ib<capB; ib++) {
                        int y = citiesOf[b][db(gen)];
                        for (int ic=0; ic<capC; ic++) {
                            int z = citiesOf[c][dc(gen)];

                            vector<int> rtA = routes[a], rtB = routes[b], rtC = routes[c];

                            eraseCity(rtA,x); eraseCity(rtB,y); eraseCity(rtC,z);
                            insertBestCycle(rtB,x);
                            insertBestCycle(rtC,y);
                            insertBestCycle(rtA,z);

                            if ((int)rtA.size() < minCitiesPerPlayer) continue;
                            if ((int)rtB.size() < minCitiesPerPlayer) continue;
                            if ((int)rtC.size() < minCitiesPerPlayer) continue;

                            twoOptCycle(rtA); twoOptCycle(rtB); twoOptCycle(rtC);

                            double costA = cycleCost(rtA), costB = cycleCost(rtB), costC = cycleCost(rtC);
                            int loadA=(int)rtA.size(), loadB=(int)rtB.size(), loadC=(int)rtC.size();

                            double newUa=utilityBy(costA,loadA);
                            double newUb=utilityBy(costB,loadB);
                            double newUc=utilityBy(costC,loadC);

                            double newPot = newPotential3(a,costA,loadA,b,costB,loadB,c,costC,loadC);

                            if (acceptCycle3(oldPot, oldU[a],newUa, oldU[b],newUb, oldU[c],newUc, newPot)) {
                                if (newPot < best.newPot - 1e-12) {
                                    best.type=3; best.a=a; best.b=b; best.c=c;
                                    best.x=x; best.y=y; best.z=z; best.newPot=newPot;
                                }
                            }
                        }
                    }
                }
            }
        }

        return best;
    }

    void applyAction(const Action& act) {
        if (act.type == 1) {
            int a=act.a,b=act.b,x=act.x;
            if (load(b) <= minCitiesPerPlayer) return;
            eraseCity(routes[b], x);
            cityOwner[x]=a;
            insertBestCycle(routes[a], x);
            localOptimize(a);
            localOptimize(b);
        } else if (act.type == 2) {
            int a=act.a,b=act.b,x=act.x,y=act.y;
            eraseCity(routes[a], x);
            eraseCity(routes[b], y);
            cityOwner[x]=b;
            cityOwner[y]=a;
            insertBestCycle(routes[a], y);
            insertBestCycle(routes[b], x);
            localOptimize(a);
            localOptimize(b);
        } else if (act.type == 3) {
            int a=act.a,b=act.b,c=act.c,x=act.x,y=act.y,z=act.z;
            eraseCity(routes[a], x);
            eraseCity(routes[b], y);
            eraseCity(routes[c], z);
            cityOwner[x]=b;
            cityOwner[y]=c;
            cityOwner[z]=a;
            insertBestCycle(routes[b], x);
            insertBestCycle(routes[c], y);
            insertBestCycle(routes[a], z);
            localOptimize(a);
            localOptimize(b);
            localOptimize(c);
        }
    }

public:
    MmTSPPotentialGame(int numPlayers, mt19937& rng,
                       int minCitiesEach, double lambdaBal, bool enable3)
        : K(numPlayers), gen(rng),
          minCitiesPerPlayer(minCitiesEach),
          lambdaBalance(lambdaBal),
          enable3cycle(enable3) {
        routes.assign(K, {});
        cityOwner.assign(N, -1);
        playerCost.assign(K, 0.0);
    }

    void initializeRandomBalanced() {
        vector<int> unassigned(N);
        iota(unassigned.begin(), unassigned.end(), 0);
        shuffle(unassigned.begin(), unassigned.end(), gen);

        for (int p=0; p<K; p++) routes[p].clear();

        // round-robin assignment to ensure non-empty
        for (int idx=0; idx<N; idx++) {
            int p = idx % K;
            int c = unassigned[idx];
            routes[p].push_back(c);
            cityOwner[c] = p;
        }

        // enforce minCitiesPerPlayer by simple repair if needed
        // (for safety when N small vs K)
        for (int p=0; p<K; p++) {
            while ((int)routes[p].size() < minCitiesPerPlayer) {
                // steal from the largest route
                int q = max_element(routes.begin(), routes.end(),
                                    [](auto& a, auto& b){ return a.size() < b.size(); }) - routes.begin();
                if ((int)routes[q].size() <= minCitiesPerPlayer) break;
                int c = routes[q].back();
                routes[q].pop_back();
                routes[p].push_back(c);
                cityOwner[c] = p;
            }
        }

        for (int p=0; p<K; p++) twoOptCycle(routes[p]);
        recomputeCosts();

        if (!checkFeasibleOnce()) {
            cerr << "Initialization produced infeasible solution.\n";
            exit(1);
        }
    }

    void solveEquilibrium(int maxIterations) {
        for (int iter=0; iter<maxIterations; iter++) {
            double pot0 = potential();
            Action best = findBestAction();
            if (best.type == 0 || !(best.newPot < pot0 - 1e-12)) break;

            applyAction(best);

            if (!checkFeasibleOnce()) {
                cerr << "Infeasible after action.\n";
                exit(1);
            }

            if (iter % 50 == 0) {
                cout << "Iter " << iter
                     << " | Pot: " << potential()
                     << " | Total: " << totalCost(routes)
                     << " | Loads: ";
                for (int p=0; p<K; p++) cout << load(p) << " ";
                cout << "\n";
            }
        }

        for (int p=0; p<K; p++) localOptimize(p);
    }

    vector<vector<int>> getRoutes() const { return routes; }
    double getTotalCost() const { return totalCost(routes); }
    vector<double> getPlayerCosts() const { return playerCost; }

    double jainFairness() const {
        double sum = accumulate(playerCost.begin(), playerCost.end(), 0.0);
        double sumSq = 0.0;
        for (double c : playerCost) sumSq += c*c;
        if (sumSq <= 1e-18) return 1.0;
        return (sum*sum)/(K*sumSq);
    }
};

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    string file = "eil51.tsp";
    int K = 3;
    int RUNS = 50;
    double lambdaBal = 500.0;
    int minCitiesEach = 2;   // paper often uses >=2 per tour
    int maxIter = 600;
    bool enable3cycle = true;

    if (argc >= 2) file = argv[1];
    if (argc >= 3) K = stoi(argv[2]);
    if (argc >= 4) RUNS = stoi(argv[3]);
    if (argc >= 5) lambdaBal = stod(argv[4]);
    if (argc >= 6) minCitiesEach = stoi(argv[5]);
    if (argc >= 7) maxIter = stoi(argv[6]);
    if (argc >= 8) enable3cycle = (stoi(argv[7]) != 0);

    readTSPLIB(file);
    mt19937 gen(random_device{}());

    double bestCost = numeric_limits<double>::infinity();
    vector<vector<int>> bestRoutes;
    double bestFair = 0.0;

    cout << "=== M-mTSP Potential Game (cycles, non-predetermined depots) ===\n";
    cout << "File: " << file << " | N=" << N << " | K=" << K << "\n";
    cout << "runs=" << RUNS << " | lambda=" << lambdaBal
         << " | minCitiesEach=" << minCitiesEach
         << " | maxIter=" << maxIter
         << " | 3-cycle=" << (enable3cycle ? "ON" : "OFF") << "\n\n";

    for (int run=1; run<=RUNS; run++) {
        MmTSPPotentialGame game(K, gen, minCitiesEach, lambdaBal, enable3cycle);
        game.initializeRandomBalanced();

        cout << "Run " << run << " initial total: " << game.getTotalCost() << "\n";
        game.solveEquilibrium(maxIter);

        double cost = game.getTotalCost();
        double fair = game.jainFairness();
        cout << "Run " << run << " final total: " << cost << " | Jain: " << fair << "\n";

        if (cost < bestCost) {
            bestCost = cost;
            bestRoutes = game.getRoutes();
            bestFair = fair;
        }
    }

    cout << "\n====================\n";
    cout << "BEST (over random starts)\n";
    cout << "Total Cost: " << bestCost << " | Jain: " << bestFair << "\n\n";

    for (int p=0; p<K; p++) {
        cout << "Player " << (p+1) << " (" << bestRoutes[p].size() << " cities): ";
        for (int c : bestRoutes[p]) cout << (c+1) << " ";
        cout << " | cost=" << cycleCost(bestRoutes[p]) << "\n";
    }
    return 0;
}