#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <limits>
#include <random>
#include <ctime>
#include <sstream>
#include <numeric>

using namespace std;

struct City { double x=0, y=0; };

int N = 0;
vector<City> cities;
vector<vector<double>> distMat;

double euclid(const City& a, const City& b) {
    double dx = a.x - b.x, dy = a.y - b.y;
    return sqrt(dx*dx + dy*dy);
}

void readTSPLIB(const string& file) {
    ifstream in(file);
    if (!in) { cerr << "Cannot open file: " << file << "\n"; exit(1); }

    string line;
    while (getline(in, line)) {
        if (line.find("DIMENSION") != string::npos) {
            for (char& c : line) if (c == ':') c = ' ';
            string tmp; stringstream ss(line);
            ss >> tmp >> N;
        }
        if (line.find("NODE_COORD_SECTION") != string::npos) break;
    }

    if (N <= 0) { cerr << "Failed to read DIMENSION.\n"; exit(1); }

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

/* ---------- Your TSP pieces ---------- */

double tourLengthCycle(const vector<int>& tour) {
    double len = 0.0;
    for (int i = 0; i < (int)tour.size(); i++)
        len += distMat[tour[i]][tour[(i + 1) % (int)tour.size()]];
    return len;
}

int randomK(int N, mt19937& rng) {
    int maxK = max(2, (int)sqrt((double)N));
    maxK = min(maxK, N - 1);
    uniform_int_distribution<int> kd(2, maxK);
    return kd(rng);
}

vector<int> randomizedNN(int start, int k, mt19937& rng) {
    vector<int> tour;
    tour.reserve(N);
    vector<char> used(N, 0);

    int cur = start;
    used[cur] = 1;
    tour.push_back(cur);

    vector<pair<double,int>> cand;
    cand.reserve(N);

    for (int step = 1; step < N; step++) {
        cand.clear();
        for (int j = 0; j < N; j++)
            if (!used[j])
                cand.push_back({distMat[cur][j], j});

        int take = min(k, (int)cand.size());
        nth_element(cand.begin(), cand.begin() + (take - 1), cand.end(),
                    [](auto& a, auto& b){ return a.first < b.first; });

        cand.resize(take);
        sort(cand.begin(), cand.end(),
             [](auto& a, auto& b){ return a.first < b.first; });

        uniform_int_distribution<int> pick(0, take - 1);
        int nxt = cand[pick(rng)].second;

        used[nxt] = 1;
        tour.push_back(nxt);
        cur = nxt;
    }
    return tour;
}

void twoOptCycle(vector<int>& tour) {
    const double EPS = 1e-12;
    bool improved = true;
    int n = (int)tour.size();

    while (improved) {
        improved = false;
        for (int i = 1; i < n - 1 && !improved; i++) {
            int a = tour[i - 1], b = tour[i];
            for (int j = i + 1; j < n && !improved; j++) {
                int c = tour[j];
                int d = tour[(j + 1) % n];

                double before = distMat[a][b] + distMat[c][d];
                double after  = distMat[a][c] + distMat[b][d];
                if (after + EPS < before) {
                    reverse(tour.begin() + i, tour.begin() + j + 1);
                    improved = true;
                }
            }
        }
    }
}

void doubleBridgeKick(vector<int>& tour, mt19937& rng) {
    int n = (int)tour.size();
    if (n < 8) return;

    uniform_int_distribution<int> dist(1, n - 2);
    int a = dist(rng), b = dist(rng), c = dist(rng), d = dist(rng);

    vector<int> cuts = {a,b,c,d};
    sort(cuts.begin(), cuts.end());
    a = cuts[0]; b = cuts[1]; c = cuts[2]; d = cuts[3];

    vector<int> p1(tour.begin(), tour.begin() + a);
    vector<int> p2(tour.begin() + a, tour.begin() + b);
    vector<int> p3(tour.begin() + b, tour.begin() + c);
    vector<int> p4(tour.begin() + c, tour.begin() + d);
    vector<int> p5(tour.begin() + d, tour.end());

    vector<int> out; out.reserve(n);
    out.insert(out.end(), p1.begin(), p1.end());
    out.insert(out.end(), p3.begin(), p3.end());
    out.insert(out.end(), p2.begin(), p2.end());
    out.insert(out.end(), p4.begin(), p4.end());
    out.insert(out.end(), p5.begin(), p5.end());

    tour.swap(out);
}

/* ---------- mTSP: depot routes ---------- */

double routeLenDepot(const vector<int>& route, int depot) {
    // route excludes depot; path is depot -> route... -> depot
    if (route.empty()) return 0.0;
    double len = distMat[depot][route[0]];
    for (int i = 0; i < (int)route.size() - 1; i++)
        len += distMat[route[i]][route[i+1]];
    len += distMat[route.back()][depot];
    return len;
}

double mtspTotalLen(const vector<vector<int>>& routes, int depot) {
    double sum = 0.0;
    for (auto& r : routes) sum += routeLenDepot(r, depot);
    return sum;
}

// split a big cycle into M chunks (balanced by count)
vector<vector<int>> splitTourIntoMRoutes(const vector<int>& fullTour, int depot, int M) {
    // fullTour includes all nodes (including depot somewhere). We'll remove depot, then split.
    vector<int> nodes;
    nodes.reserve(fullTour.size());
    for (int v : fullTour) if (v != depot) nodes.push_back(v);

    vector<vector<int>> routes(M);
    int n = (int)nodes.size();

    int base = n / M;
    int rem  = n % M;

    int idx = 0;
    for (int i = 0; i < M; i++) {
        int take = base + (i < rem ? 1 : 0);
        for (int t = 0; t < take; t++) routes[i].push_back(nodes[idx++]);
    }
    return routes;
}

// 2-opt for a depot path (not a cycle)
void twoOptPath(vector<int>& route, int depot) {
    const double EPS = 1e-12;
    int n = (int)route.size();
    if (n < 4) return;

    bool improved = true;
    while (improved) {
        improved = false;

        for (int i = 0; i < n - 2 && !improved; i++) {
            int a = (i == 0 ? depot : route[i - 1]);
            int b = route[i];

            for (int j = i + 1; j < n - 1 && !improved; j++) {
                int c = route[j];
                int d = route[j + 1];

                double before = distMat[a][b] + distMat[c][d];
                double after  = distMat[a][c] + distMat[b][d];

                if (after + EPS < before) {
                    reverse(route.begin() + i, route.begin() + j + 1);
                    improved = true;
                }
            }
        }
    }
}

static void printRoute1Based(ostream& os, const vector<int>& route, int depot) {
    os << (depot + 1) << " ";
    for (int v : route) os << (v + 1) << " ";
    os << (depot + 1);
}

int main() {
    readTSPLIB("tst11.tsp");      // SAME dataset
    const int depot = 0;          // city 1 as depot
    const int M = 3;              // <-- number of salesmen (change)

    mt19937 rng((unsigned)time(nullptr));
    uniform_int_distribution<int> startDist(0, N - 1);

    double bestTotal = numeric_limits<double>::infinity();
    vector<vector<int>> bestRoutes;

    ofstream log("all_iterations_mtsp.txt");
    if (!log) { cerr << "Cannot create all_iterations_mtsp.txt\n"; return 1; }
    log.setf(std::ios::fixed);
    log.precision(10);

    const int ITER = 5000;
    const int KICKS_PER_START = 5;

    for (int it = 1; it <= ITER; it++) {
        int start = startDist(rng);
        int kNow = randomK(N, rng);

        // 1) build a good global tour (your TSP heuristic)
        vector<int> globalTour = randomizedNN(start, kNow, rng);
        twoOptCycle(globalTour);

        for (int k = 0; k < KICKS_PER_START; k++) {
            vector<int> tmp = globalTour;
            doubleBridgeKick(tmp, rng);
            twoOptCycle(tmp);
            if (tourLengthCycle(tmp) < tourLengthCycle(globalTour)) globalTour.swap(tmp);
        }

        // 2) split into M salesman routes
        vector<vector<int>> routes = splitTourIntoMRoutes(globalTour, depot, M);

        // 3) improve each route with 2-opt path
        for (auto& r : routes) twoOptPath(r, depot);

        double total = mtspTotalLen(routes, depot);

        // log iteration
        log << "Iter " << it << " | k=" << kNow << " | total=" << total << "\n";
        for (int s = 0; s < M; s++) {
            log << "  S" << (s+1) << " len=" << routeLenDepot(routes[s], depot) << " route: ";
            printRoute1Based(log, routes[s], depot);
            log << "\n";
        }

        if (total < bestTotal) {
            bestTotal = total;
            bestRoutes = routes;
        }
    }

    cout << "\n===== FINAL BEST mTSP =====\n";
    cout.setf(std::ios::fixed);
    cout.precision(10);

    cout << "Salesmen: " << M << "\n";
    cout << "Depot (1-based): " << (depot + 1) << "\n";
    cout << "Best Total Length: " << bestTotal << "\n\n";

    for (int s = 0; s < M; s++) {
        cout << "Salesman " << (s+1) << " length: " << routeLenDepot(bestRoutes[s], depot) << "\n";
        cout << "Route (1-based): ";
        printRoute1Based(cout, bestRoutes[s], depot);
        cout << "\n\n";
    }

    cout << "Saved all iteration solutions to: all_iterations_mtsp.txt\n";
    return 0;
}
