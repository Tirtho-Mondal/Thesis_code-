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

struct City {
    double x = 0, y = 0;
};

int N = 0;
vector<City> cities;
vector<vector<double>> distMat;

double euclid(const City& a, const City& b) {
    double dx = a.x - b.x;
    double dy = a.y - b.y;
    return sqrt(dx*dx + dy*dy);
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
                    [](const pair<double,int>& a, const pair<double,int>& b) {
                        return a.first < b.first;
                    });

        cand.resize(take);
        sort(cand.begin(), cand.end(),
             [](const pair<double,int>& a, const pair<double,int>& b) {
                 return a.first < b.first;
             });

        uniform_int_distribution<int> pick(0, take - 1);
        int nxt = cand[pick(rng)].second;

        used[nxt] = 1;
        tour.push_back(nxt);
        cur = nxt;
    }

    return tour;
}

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
                    improved = true;
                }
            }
        }
    }
}

void doubleBridgeKick(vector<int>& tour, mt19937& rng) {
    if (N < 8) return;

    uniform_int_distribution<int> dist(1, N - 2);

    int a = dist(rng), b = dist(rng), c = dist(rng), d = dist(rng);

    vector<int> cuts = {a, b, c, d};
    sort(cuts.begin(), cuts.end());
    a = cuts[0]; b = cuts[1]; c = cuts[2]; d = cuts[3];

    vector<int> p1(tour.begin(), tour.begin() + a);
    vector<int> p2(tour.begin() + a, tour.begin() + b);
    vector<int> p3(tour.begin() + b, tour.begin() + c);
    vector<int> p4(tour.begin() + c, tour.begin() + d);
    vector<int> p5(tour.begin() + d, tour.end());

    vector<int> out;
    out.reserve(N);

    out.insert(out.end(), p1.begin(), p1.end());
    out.insert(out.end(), p3.begin(), p3.end());
    out.insert(out.end(), p2.begin(), p2.end());
    out.insert(out.end(), p4.begin(), p4.end());
    out.insert(out.end(), p5.begin(), p5.end());

    tour.swap(out);
}

double exactSolve(vector<int>& bestTour) {
    vector<int> perm(N);
    iota(perm.begin(), perm.end(), 0);

    double best = numeric_limits<double>::infinity();

    do {
        double len = tourLength(perm);
        if (len < best) {
            best = len;
            bestTour = perm;
        }
    } while (next_permutation(perm.begin() + 1, perm.end()));

    return best;
}

static void printTour1Based(ostream& os, const vector<int>& tour) {
    for (int i = 0; i < (int)tour.size(); i++) os << (tour[i] + 1) << " ";
    os << (tour[0] + 1);
}

int main() {
    readTSPLIB("burma14.tsp");   // Change file if needed

    mt19937 rng((unsigned)time(nullptr));
    uniform_int_distribution<int> startDist(0, N - 1);

    vector<int> bestTour;
    double bestLen = numeric_limits<double>::infinity();

    ofstream log("all_iterations.txt");
    if (!log) {
        cerr << "Cannot create output file all_iterations.txt\n";
        return 1;
    }
    log.setf(std::ios::fixed);
    log.precision(10);

    if (N <= 9) {
        bestLen = exactSolve(bestTour);

        log << "Exact best length: " << bestLen << "\n";
        log << "Exact best route: ";
        printTour1Based(log, bestTour);
        log << "\n";

    } else {
        const int ITER = 5000;
        const int KICKS_PER_START = 5;

        for (int it = 1; it <= ITER; it++) {
            int start = startDist(rng);
            int kNow = randomK(N, rng);

            vector<int> cur = randomizedNN(start, kNow, rng);
            twoOpt(cur);
            double curLen = tourLength(cur);

            for (int k = 0; k < KICKS_PER_START; k++) {
                vector<int> tmp = cur;
                doubleBridgeKick(tmp, rng);
                twoOpt(tmp);

                double tmpLen = tourLength(tmp);
                if (tmpLen < curLen) {
                    cur.swap(tmp);
                    curLen = tmpLen;
                }
            }

            // ✅ LOG THIS ITERATION SOLUTION
            log << "Iter " << it << " | k=" << kNow << " | len=" << curLen << " | tour: ";
            printTour1Based(log, cur);
            log << "\n";

            // ✅ TRACK GLOBAL BEST
            if (curLen < bestLen) {
                bestLen = curLen;
                bestTour = cur;
            }
        }
    }

    cout << "\n===== FINAL BEST =====\n";
    cout.setf(std::ios::fixed);
    cout.precision(10);

    cout << "Best Tour Length: " << bestLen << "\n";
    cout << "Route (1-based):\n";
    printTour1Based(cout, bestTour);
    cout << "\n";

    cout << "\nSaved all iteration solutions to: all_iterations.txt\n";
    return 0;
}
