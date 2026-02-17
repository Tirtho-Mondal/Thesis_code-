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

using namespace std;

struct City {
    double x = 0, y = 0;
};

int N = 0;
vector<City> cities;
vector<vector<double>> distMat;

double euclid(const City& a, const City& b) {
    double dx = a.x - b.x;
    double dy = a.y - b.y;
    return sqrt(dx*dx + dy*dy); // NO ROUNDING
}

void readTSPLIB(const string& file) {
    ifstream in(file);
    if (!in) {
        cerr << "Cannot open file: " << file << "\n";
        exit(1);
    }

    string line;
    while (getline(in, line)) {
        if (line.find("DIMENSION") != string::npos) {
            // Works for "DIMENSION: 51" or "DIMENSION : 51"
            for (char& c : line) if (c == ':') c = ' ';
            string tmp;
            stringstream ss(line);
            ss >> tmp >> N;
        }
        if (line.find("NODE_COORD_SECTION") != string::npos) break;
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

double tourLength(const vector<int>& tour) {
    double len = 0.0;
    for (int i = 0; i < N; i++)
        len += distMat[tour[i]][tour[(i + 1) % N]];
    return len;
}

// Pick randomly among the k nearest unused neighbors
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
            if (!used[j]) cand.push_back({distMat[cur][j], j});

        int take = min(k, (int)cand.size());
        nth_element(cand.begin(), cand.begin() + (take - 1), cand.end(),
                    [](auto& p1, auto& p2){ return p1.first < p2.first; });
        cand.resize(take);
        // optional: sort among the k-nearest so distribution is stable
        sort(cand.begin(), cand.end(),
             [](auto& p1, auto& p2){ return p1.first < p2.first; });

        uniform_int_distribution<int> pick(0, take - 1);
        int nxt = cand[pick(rng)].second;

        used[nxt] = 1;
        tour.push_back(nxt);
        cur = nxt;
    }

    return tour;
}

// 2-opt with first-improvement (faster, helps more iterations)
void twoOpt(vector<int>& tour) {
    const double EPS = 1e-12;
    bool improved = true;

    while (improved) {
        improved = false;

        for (int i = 1; i < N - 1 && !improved; i++) {
            int a = tour[i - 1];
            int b = tour[i];

            for (int j = i + 1; j < N && !improved; j++) {
                int c = tour[j];
                int d = tour[(j + 1) % N];

                double before = distMat[a][b] + distMat[c][d];
                double after  = distMat[a][c] + distMat[b][d];

                if (after + EPS < before) {
                    reverse(tour.begin() + i, tour.begin() + j + 1);
                    improved = true; // restart scan
                }
            }
        }
    }
}

// Double-bridge kick: classic ILS perturbation for TSP
void doubleBridgeKick(vector<int>& tour, mt19937& rng) {
    if (N < 8) return;

    uniform_int_distribution<int> dist(1, N - 2);

    int a = dist(rng);
    int b = dist(rng);
    int c = dist(rng);
    int d = dist(rng);

    vector<int> cuts = {a, b, c, d};
    sort(cuts.begin(), cuts.end());
    a = cuts[0]; b = cuts[1]; c = cuts[2]; d = cuts[3];

    // segments: [0,a) [a,b) [b,c) [c,d) [d,N)
    vector<int> p1(tour.begin(), tour.begin() + a);
    vector<int> p2(tour.begin() + a, tour.begin() + b);
    vector<int> p3(tour.begin() + b, tour.begin() + c);
    vector<int> p4(tour.begin() + c, tour.begin() + d);
    vector<int> p5(tour.begin() + d, tour.end());

    // recombine in a non-trivial way (one standard pattern)
    vector<int> out;
    out.reserve(N);
    out.insert(out.end(), p1.begin(), p1.end());
    out.insert(out.end(), p3.begin(), p3.end());
    out.insert(out.end(), p2.begin(), p2.end());
    out.insert(out.end(), p4.begin(), p4.end());
    out.insert(out.end(), p5.begin(), p5.end());

    tour.swap(out);
}

int main() {
    readTSPLIB("eil51.tsp");

    mt19937 rng((unsigned)time(nullptr));
    uniform_int_distribution<int> startDist(0, N - 1);

    vector<int> bestTour;
    double bestLen = numeric_limits<double>::infinity();

    const int ITER = 500;
    const int K = 6;             // randomized NN breadth
    const int KICKS_PER_START = 5; // local escapes per start

    for (int it = 1; it <= ITER; it++) {
        int start = startDist(rng);

        // build a decent starting point
        vector<int> cur = randomizedNN(start, K, rng);
        twoOpt(cur);

        // ILS loop: kick + re-opt
        for (int k = 0; k < KICKS_PER_START; k++) {
            vector<int> tmp = cur;
            doubleBridgeKick(tmp, rng);
            twoOpt(tmp);

            if (tourLength(tmp) < tourLength(cur))
                cur.swap(tmp);
        }

        double len = tourLength(cur);

        if (len < bestLen) {
            bestLen = len;
            bestTour = cur;
            cout << "Iter " << it << " new best = " << bestLen << "\n";
        }
    }

    cout << "\n===== FINAL BEST (double precision metric) =====\n";
    cout.setf(std::ios::fixed);
    cout.precision(10);
    cout << "Best Tour Length: " << bestLen << "\n";
    cout << "Route (1-based):\n";
    for (int i = 0; i < N; i++) cout << bestTour[i] + 1 << " ";
    cout << bestTour[0] + 1 << "\n";

    return 0;
}
