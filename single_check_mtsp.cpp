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

int N = 0;
vector<City> cities;
vector<vector<double>> distMat;

/* ===== Logging ===== */
ofstream logFile("interaction_log.txt");
bool logThisRound = true;

/* ===== Helpers for logging ===== */
void logRoute(const vector<int>& route, const string& label) {
    logFile << label;
    for (int v : route) logFile << v + 1 << " ";
    logFile << "\n";
}

double euclid(const City& a, const City& b) {
    return hypot(a.x - b.x, a.y - b.y);
}

void readTSPLIB(const string& file) {
    ifstream in(file);
    if (!in) {
        cerr << "Cannot open file.\n";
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
    for (int i = 0; i + 1 < route.size(); i++)
        total += distMat[route[i]][route[i + 1]];
    return total;
}

/* ===== 2-opt ===== */
void twoOptRoute(vector<int>& rt) {
    int m = rt.size();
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

/* ================= GAME ================= */

class mTSPGame {
private:
    int K;
    int DEPOT;
    mt19937& gen;

    vector<vector<int>> routes;
    vector<int> cityOwner;
    vector<double> playerRouteCost;

    int minCitiesPerPlayer;
    double lambdaBalance;

    int load(int p) const { return routes[p].size() - 2; }
    double avgLoad() const { return (double)(N - 1) / K; }

    double utility(int p) const {
        double bal = fabs(load(p) - avgLoad());
        return playerRouteCost[p] + lambdaBalance * bal;
    }

    void removeCityFromRoute(int p, int c) {
        auto& rt = routes[p];
        for (int i = 1; i < rt.size() - 1; i++)
            if (rt[i] == c) {
                rt.erase(rt.begin() + i);
                return;
            }
    }

    void insertCityBest(int p, int c) {
        auto& rt = routes[p];
        int bestPos = 1;
        double bestDelta = numeric_limits<double>::max();

        for (int pos = 1; pos < rt.size(); pos++) {
            int a = rt[pos - 1], b = rt[pos];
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

    void logAllRoutes() {
        logFile << "\n--- CURRENT ROUTES ---\n";
        for (int p = 0; p < K; p++) {
            logFile << "Player " << p + 1 << ": ";
            for (int v : routes[p]) logFile << v + 1 << " ";
            logFile << "| Cost: " << playerRouteCost[p]
                    << " | Load: " << load(p)
                    << " | Utility: " << utility(p) << "\n";
        }
        logFile << "----------------------\n";
    }

    bool bestResponse(int player) {

        double baseU = utility(player);

        if (logThisRound) {
            logFile << "\n====================================\n";
            logFile << "Player " << player + 1 << " evaluating\n";
            logAllRoutes();
        }

        struct Action {
            int type;
            int other;
            int cOther;
            int cMine;
            double newU;
        } best{0, -1, -1, -1, baseU};

        vector<int> myCities;
        for (int i = 1; i < routes[player].size() - 1; i++)
            myCities.push_back(routes[player][i]);

        for (int other = 0; other < K; other++) {
            if (other == player) continue;

            vector<int> otherCities;
            for (int i = 1; i < routes[other].size() - 1; i++)
                otherCities.push_back(routes[other][i]);

            /* ===== MOVE ===== */
            for (int c : otherCities) {

                vector<int> rtP = routes[player];
                vector<int> rtO = routes[other];

                for (int i = 1; i < rtO.size() - 1; i++)
                    if (rtO[i] == c) { rtO.erase(rtO.begin() + i); break; }

                rtP.insert(rtP.end() - 1, c);
                twoOptRoute(rtP);

                double newU = routeCost(rtP)
                              + lambdaBalance * fabs((rtP.size()-2) - avgLoad());

                if (logThisRound)
                    logFile << "  Testing MOVE city "
                            << c + 1 << " from Player "
                            << other + 1
                            << " -> newU = " << newU << "\n";

                if (newU < best.newU)
                    best = {1, other, c, -1, newU};
            }

            /* ===== SWAP ===== */
            for (int cMine : myCities) {
                for (int cOther : otherCities) {

                    vector<int> rtP = routes[player];
                    vector<int> rtO = routes[other];

                    for (int i = 1; i < rtP.size() - 1; i++)
                        if (rtP[i] == cMine) { rtP.erase(rtP.begin() + i); break; }

                    for (int i = 1; i < rtO.size() - 1; i++)
                        if (rtO[i] == cOther) { rtO.erase(rtO.begin() + i); break; }

                    rtP.insert(rtP.end() - 1, cOther);
                    twoOptRoute(rtP);

                    double newU = routeCost(rtP)
                                  + lambdaBalance * fabs((rtP.size()-2) - avgLoad());

                    if (logThisRound)
                        logFile << "  Testing SWAP "
                                << cMine + 1 << " <-> "
                                << cOther + 1
                                << " with Player "
                                << other + 1
                                << " -> newU = " << newU << "\n";

                    if (newU < best.newU)
                        best = {2, other, cOther, cMine, newU};
                }
            }
        }

        if (best.type == 0) {
            if (logThisRound)
                logFile << "  No improving action.\n";
            return false;
        }

        if (logThisRound)
            logFile << "\n>> APPLYING BEST ACTION\n";

        if (best.type == 1) {
            removeCityFromRoute(best.other, best.cOther);
            cityOwner[best.cOther] = player;
            insertCityBest(player, best.cOther);
        } else {
            removeCityFromRoute(player, best.cMine);
            removeCityFromRoute(best.other, best.cOther);

            cityOwner[best.cMine] = best.other;
            cityOwner[best.cOther] = player;

            insertCityBest(player, best.cOther);
            insertCityBest(best.other, best.cMine);
        }

        localOptimize(player);
        localOptimize(best.other);

        if (logThisRound) {
            logFile << "After Action:\n";
            logAllRoutes();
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
    }

    void initializeRandomBalanced() {
        vector<int> unassigned;
        for (int i = 0; i < N; i++)
            if (i != DEPOT) unassigned.push_back(i);

        shuffle(unassigned.begin(), unassigned.end(), gen);

        for (int k = 0; k < K; k++)
            routes[k] = {DEPOT, DEPOT};

        for (int i = 0; i < unassigned.size(); i++) {
            int p = i % K;
            int c = unassigned[i];
            routes[p].insert(routes[p].end() - 1, c);
            cityOwner[c] = p;
        }

        for (int p = 0; p < K; p++)
            localOptimize(p);
    }

    void solveNashEquilibrium() {
        findNashEquilibriumStep();
        logThisRound = false;
    }

    bool findNashEquilibriumStep() {
        bool anyChange = false;
        for (int p = 0; p < K; p++)
            if (bestResponse(p)) anyChange = true;
        return !anyChange;
    }
};

int main() {
    readTSPLIB("tst11.tsp");
    mt19937 gen(random_device{}());

    mTSPGame game(3, 0, gen);
    game.initializeRandomBalanced();
    game.solveNashEquilibrium();

    logFile.close();
    cout << "Detailed interaction saved to interaction_log.txt\n";
    return 0;
}
