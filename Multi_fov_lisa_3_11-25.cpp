// Lisa_MFOV_main_VS2022.cpp — Visual Studio 2022 (no args needed)
// Build:
//  Project → Properties → C/C++ → Language → ISO C++17 (/std:c++17)
//  C/C++ → General → Additional Include Directories:   C:\opencv\build\include; C:\eigen
//  Linker → General → Additional Library Directories:  C:\opencv\build\x64\vc16\lib
//  Linker → Input → Additional Dependencies:           opencv_world4xx.lib (or your modules)

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <array>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <iomanip>

#include <opencv2/opencv.hpp>
#include <Eigen>

using namespace std;

// ------------------------------- Utilities -------------------------------
static vector<string> split_csv_line(const string& s) {
    vector<string> out; string cur; bool inq = false;
    for (char c : s) {
        if (c == '"') { inq = !inq; continue; }
        if (!inq && c == ',') { out.push_back(cur); cur.clear(); }
        else cur.push_back(c);
    }
    out.push_back(cur);
    return out;
}
static double interstar_angle(const Eigen::Vector3d& u_in, const Eigen::Vector3d& v_in) {
    Eigen::Vector3d u = u_in.normalized(), v = v_in.normalized();
    double dot = max(-1.0, min(1.0, u.dot(v)));
    double s = u.cross(v).norm();
    return atan2(s, dot) * 180.0 / CV_PI;
}

// ---------------------- Morphological filtering -------------------------
cv::Mat apply_morph_filter(const cv::Mat& img, int bmi = 9, int bmo = 11, int it = 1) {
    CV_Assert(img.type() == CV_8U);
    cv::Mat k1 = cv::getStructuringElement(cv::MORPH_RECT, { 2,2 });
    cv::Mat e; cv::erode(img, e, k1, { -1,-1 }, it);
    cv::Mat K; cv::dilate(e, K, k1, { -1,-1 }, it);

    int dbm = (bmo - bmi) / 2;
    cv::Mat bmx = cv::Mat::ones(bmo, bmo, CV_8U);
    for (int r = dbm; r < bmo - dbm; r++)
        for (int c = dbm; c < bmo - dbm; c++)
            bmx.at<uint8_t>(r, c) = 0;

    cv::Mat d; cv::dilate(img, d, bmx, { -1,-1 }, it);
    cv::Mat k2 = cv::getStructuringElement(cv::MORPH_RECT, { bmo,bmo });
    cv::Mat N; cv::erode(d, N, k2, { -1,-1 }, it);

    cv::Mat minKN; cv::min(K, N, minKN);
    cv::Mat out; cv::subtract(K, minKN, out);
    return out;
}

// -------------------- Centroid extraction --------------------
struct Centroids { vector<cv::Point2d> pts; vector<double> inten; };
static void calc_moments(const cv::Mat& w, double& B10, double& B01, double& B00) {
    B00 = cv::sum(w)[0]; if (B00 == 0) { B10 = B01 = 0; return; }
    const int H = w.rows, W = w.cols; double sx = 0, sy = 0;
    for (int r = 0; r < H; r++) {
        const uint8_t* p = w.ptr<uint8_t>(r);
        for (int c = 0; c < W; c++) { double v = p[c]; sx += c * v; sy += r * v; }
    }
    B10 = sx / B00; B01 = sy / B00;
}
Centroids extract_centroids(const cv::Mat& img, double k1, double k2, double k3, int thr) {
    CV_Assert(img.type() == CV_8U);
    cv::Scalar m, s; cv::meanStdDev(img, m, s);
    double T = k1 * m[0] + k2 * s[0] + k3;
    cv::Mat bin; cv::threshold(img, bin, T - 1e-6, 255, cv::THRESH_TOZERO);

    cv::Mat lbl, stats, cen; int n = cv::connectedComponentsWithStats(bin, lbl, stats, cen);
    vector<int> count(n, 0);
    for (int r = 0; r < lbl.rows; r++) {
        const int* L = lbl.ptr<int>(r);
        for (int c = 0; c < lbl.cols; c++)count[L[c]]++;
    }

    vector<cv::Point2d> out; vector<double> inten;
    int H = img.rows, W = img.cols;
    for (int i = 1; i < n; i++) {
        if (count[i] <= thr || count[i] >= 550)continue;
        int cx = int(round(cen.at<double>(i, 0))), cy = int(round(cen.at<double>(i, 1)));
        int w = stats.at<int>(i, cv::CC_STAT_WIDTH), h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        int pad = 2; int win = min({ 2 * min(cx,W - cx),2 * min(cy,H - cy),max(w,h) + 2 * pad }); win = max(3, win);
        int half = win / 2; int x0 = max(0, cx - half), x1 = min(W, cx + half);
        int y0 = max(0, cy - half), y1 = min(H, cy + half);
        cv::Rect roi(x0, y0, max(1, x1 - x0), max(1, y1 - y0)); cv::Mat sub = bin(roi);
        double B10, B01, B00; calc_moments(sub, B10, B01, B00); if (B00 <= 0)continue;
        inten.push_back(B00); out.emplace_back(B10 + x0 - 1, B01 + y0 - 1); // (x=row, y=col)
    }
    vector<int> idx(out.size()); iota(idx.begin(), idx.end(), 0);
    sort(idx.begin(), idx.end(), [&](int a, int b) {return inten[a] > inten[b]; });
    vector<cv::Point2d> so; vector<double> si;
    for (int id : idx) { so.push_back(out[id]); si.push_back(inten[id]); }
    return { so,si };
}

// --------------------- Star database ------------------------
struct StarRow { int BaseID, OStarID; double InterAngle, BaseRA, BaseDEC, kvector; };
struct DB { vector<StarRow>rows; vector<double>k; };
DB load_db(const string& path) {
    ifstream in(path); if (!in.is_open())throw runtime_error("Cannot open DB: " + path);
    string h; getline(in, h); auto c = split_csv_line(h);
    auto f = [&](const string& n) {for (size_t i = 0; i < c.size(); i++)if (c[i] == n)return(int)i; return-1; };
    int iB = f("BaseID"), iO = f("OStarID"), iI = f("InterAngle"), iR = f("BaseRA"), iD = f("BaseDEC"), iK = f("kvector");
    if (iB < 0 || iO < 0 || iI < 0 || iR < 0 || iD < 0 || iK < 0)throw runtime_error("CSV missing columns");
    DB db; string line;
    while (getline(in, line)) {
        if (line.empty())continue; auto v = split_csv_line(line);
        if ((int)v.size() <= max({ iB,iO,iI,iR,iD,iK }))continue;
        StarRow r{ stoi(v[iB]),stoi(v[iO]),stod(v[iI]),stod(v[iR]),stod(v[iD]),stod(v[iK]) };
        db.rows.push_back(r); db.k.push_back(r.kvector);
    }
    return db;
}

// -------------------- Pyramid algorithm --------------------
using Pair = array<int, 2>;
static vector<Pair> band(const DB& db, double est, double tol, double q, double m) {
    int jb = int(floor((est - tol - q) / m)), jt = int(ceil((est + tol - q) / m));
    jb = max(0, min((int)db.k.size() - 1, jb)); jt = max(0, min((int)db.k.size() - 1, jt));
    int ks = max(0, min((int)db.rows.size() - 1, (int)db.k[jb] + 1));
    int ke = max(0, min((int)db.rows.size(), (int)db.k[jt]));
    vector<Pair>out; out.reserve(max(0, ke - ks));
    for (int i = ks; i < ke; i++) { auto& r = db.rows[i]; out.push_back({ r.BaseID,r.OStarID }); }
    return out;
}
static bool has(const Pair& p, int v) { return p[0] == v || p[1] == v; }
static vector<array<int, 4>> pyramid(const vector<double>& a, const DB& db, double q, double m, double tol) {
    auto s12 = band(db, a[0], tol, q, m), s13 = band(db, a[1], tol, q, m), s14 = band(db, a[2], tol, q, m),
        s23 = band(db, a[3], tol, q, m), s24 = band(db, a[4], tol, q, m), s34 = band(db, a[5], tol, q, m);
    vector<array<int, 3>> c1; for (auto& A : s12)for (auto& B : s13) {
        if (A[0] == B[0] || A[0] == B[1]) { int n = (A[0] == B[0]) ? 1 : 0; c1.push_back({ A[0],A[1],B[n] }); }
        else if (A[1] == B[0] || A[1] == B[1]) { int n = (A[1] == B[0]) ? 1 : 0; c1.push_back({ A[1],A[0],B[n] }); }
    }
    vector<array<int, 3>> c2; for (auto& C : s23)for (auto& T : c1)
        if (has({ T[1],T[2] }, C[0]) && has({ T[1],T[2] }, C[1]))c2.push_back(T);
    vector<array<int, 4>> c3; for (auto& T : c2)for (auto& P : s24) {
        if (P[0] == T[1] || P[1] == T[1]) { int n = (P[0] == T[1]) ? 1 : 0; c3.push_back({ T[0],T[1],T[2],P[n] }); }
        else if (P[0] == T[2] || P[1] == T[2]) { int n = (P[0] == T[2]) ? 1 : 0; c3.push_back({ T[0],T[2],T[1],P[n] }); }
    }
    vector<array<int, 4>> c4; for (auto& P : s34)for (auto& Q : c3)
        if ((Q[2] == P[0] || Q[3] == P[0]) && (Q[2] == P[1] || Q[3] == P[1]))c4.push_back(Q);
    vector<array<int, 4>> c5; for (auto& P : s14)for (auto& Q : c4) {
        bool c1b = ((Q[0] == P[0] || Q[0] == P[1]) && (Q[2] == P[0] || Q[2] == P[1]));
        bool c2b = ((Q[0] == P[0] || Q[0] == P[1]) && (Q[3] == P[0] || Q[3] == P[1]));
        if (c1b)c5.push_back({ Q[0],Q[1],Q[3],Q[2] }); else if (c2b)c5.push_back(Q);
    }
    if (c5.empty())throw runtime_error("No valid star combo");
    return c5;
}

// ------------------------- QUEST ----------------------------
struct QuestOut { Eigen::Vector4d q; Eigen::Matrix3d R; double J; };
QuestOut quest(const Eigen::Matrix3Xd& b, const Eigen::Matrix3Xd& r) {
    Eigen::VectorXd a(4); a.setConstant(0.25);
    Eigen::Matrix3d B = Eigen::Matrix3d::Zero();
    for (int k = 0; k < 4; k++)B += a(k) * (b.col(k) * r.col(k).transpose());
    double To = a.sum() + B.trace(); Eigen::Matrix3d S = B + B.transpose();
    Eigen::Vector3d Z(B(1, 2) - B(2, 1), B(2, 0) - B(0, 2), B(0, 1) - B(1, 0));
    Eigen::Matrix3d M = To * Eigen::Matrix3d::Identity() - S;
    double detM = M.determinant(); Eigen::Matrix3d adj = detM * M.inverse().transpose();
    Eigen::Vector3d X = adj * Z; double g = detM; double d = sqrt(g * g + X.squaredNorm());
    Eigen::Vector4d q; q.head<3>() = X / d; q(3) = g / d;
    Eigen::Vector3d v = q.head<3>(); double q4 = q(3);
    Eigen::Matrix3d qx; qx << 0, -v(2), v(1), v(2), 0, -v(0), -v(1), v(0), 0;
    Eigen::Matrix3d R = (q4 * q4 - v.dot(v)) * Eigen::Matrix3d::Identity() + 2 * v * v.transpose() - 2 * q4 * qx;
    double J = 0; for (int i = 0; i < 4; i++) { Eigen::Vector3d diff = b.col(i) - R * r.col(i); J += a(i) * diff.squaredNorm(); }
    return{ q,R,J };
}

// --------------------------- main ---------------------------
int main() {
    try {
        // --- Update these 4 paths to your files ---
        string csv = R"(C:\Users\AnamArif\Desktop\cellnav\Multi_Fov_datbase_files\MultiFov_Database_mag6.csv)";
        string cam1 = R"(C:\Users\AnamArif\Desktop\cellnav\set_99\set_99\cam1_image_9920250901T233245700.png)";
        string cam2 = R"(C:\Users\AnamArif\Desktop\cellnav\set_99\set_99\cam2_image_9920250901T233245700.png)";
        string cam3 = R"(C:\Users\AnamArif\Desktop\cellnav\set_99\set_99\cam3_image_9920250901T233245700.png)";
        //string csv = R"(C:\Users\AnamArif\Desktop\Db_python_codes\CatAlSHAB_from_Hipparcos.csv)";
        DB db = load_db(csv);
        cout << "Loaded rows: " << db.rows.size() << "\n";

        cv::Mat i1 = cv::imread(cam1, 0), i2 = cv::imread(cam2, 0), i3 = cv::imread(cam3, 0);
        if (i1.empty() || i2.empty() || i3.empty()) throw runtime_error("Image not found");
        cv::flip(i3, i3, -1);

        // pixel scale (matches your Python)
        double pixel_size_default = 2.2e-3; // mm
        int bin = (int)(2592.0 / i1.cols);
        double pp = bin * pixel_size_default;

        // preprocess + centroid
        auto c1 = extract_centroids(apply_morph_filter(i1), 1.05, 1.0, 0, 6);
        auto c2 = extract_centroids(apply_morph_filter(i2), 1.05, 1.0, 0, 6);
        auto c3 = extract_centroids(apply_morph_filter(i3), 1.05, 1.0, 0, 6);

        // build Stars = [Colc, Rowc, cam_label]
        vector<array<double, 3>> Stars;
        auto push = [&](const cv::Mat& im, const vector<cv::Point2d>& p, int cam) {
            double Rowhalf = im.cols / 2.0, Colhalf = im.rows / 2.0;
            for (auto& s : p) {
                double Rowc = -s.x + Rowhalf;
                double Colc = -Colhalf + s.y;
                Stars.push_back({ Colc,Rowc,(double)cam });
            }
            };
        push(i1, c1.pts, 1); push(i2, c2.pts, 2); push(i3, c3.pts, 3);

        // sort by intensity desc
        vector<double> I; I.insert(I.end(), c1.inten.begin(), c1.inten.end());
        I.insert(I.end(), c2.inten.begin(), c2.inten.end());
        I.insert(I.end(), c3.inten.begin(), c3.inten.end());
        if (Stars.size() < 4) throw runtime_error("Not enough stars after filtering");
        vector<int> idx(Stars.size()); iota(idx.begin(), idx.end(), 0);
        sort(idx.begin(), idx.end(), [&](int a, int b) {return I[a] > I[b]; });
        vector<array<double, 3>> S; S.reserve(idx.size()); for (int id : idx)S.push_back(Stars[id]);

        // camera transforms (to cam1)
        Eigen::Matrix3d C12, C13;
        C12 << -0.231455181188183, -0.788907142817881, 0.569257427805798,
            0.781712318148745, -0.499133125584848, -0.373887649700301,
            0.579097876663056, 0.358457309808055, 0.732225379435534;
        C13 << -0.245392172392178, 0.779968989780926, 0.575700009198129,
            -0.765556450765655, -0.520240718863577, 0.378513305296707,
            0.594731462063329, -0.347846789998602, 0.724773757402313;

        const double f[3] = { 74.85,74.97,75.05 };
        vector<Eigen::Vector3d> V; V.reserve(S.size());
        for (auto& s : S) {
            double X = s[0], Y = s[1]; int cam = (int)s[2];
            double f_ = f[cam - 1]; double sc = pp / f_; double d = sqrt(1 + (X * X + Y * Y) * (sc * sc));
            Eigen::Vector3d v(X * sc / d, Y * sc / d, 1.0 / d);
            if (cam == 2)v = C12 * v; else if (cam == 3)v = C13 * v;
            V.push_back(v);
        }

        // sweep 4-star combinations (i fixed at 0 like Python) → compute 6 angles → pyramid
        const double qk = 0.00255541, mk = 5.17081e-05, tol = 0.05;
        bool found = false; vector<array<int, 4>> comb; array<int, 4> chosen{ 0,1,2,3 };
        int N = (int)V.size();
        for (int dj = 1; dj < N && !found; ++dj) {
            for (int dk = 1; dk < N - dj && !found; ++dk) {
                for (int dl = 1; dl < N - dj - dk && !found; ++dl) {
                    int i = 0, j = i + dj, k = j + dk, l = k + dl;
                    if (l >= N) break;
                    vector<Eigen::Vector3d> Vs_sel = { V[i],V[j],V[k],V[l] };
                    vector<double> ang; ang.reserve(6);
                    for (int p = 0; p < 4; p++)for (int q = p + 1; q < 4; q++) ang.push_back(interstar_angle(Vs_sel[p], Vs_sel[q]));
                    try {
                        auto r = pyramid(ang, db, qk, mk, tol);
                        if (r.size() == 1) { comb = r; chosen = { i,j,k,l }; found = true; }
                    }
                    catch (...) {/*no match for this set*/ }
                }
            }
        }
        if (!found) throw runtime_error("No pyramid match found.");

        array<int, 4> ids = comb[0]; // BaseIDs

        // fetch RA/DEC → reference vectors
        auto get_ra_dec = [&](int B) { for (const auto& row : db.rows) if (row.BaseID == B) return pair<double, double>(row.BaseRA, row.BaseDEC);
        throw runtime_error("BaseID not in DB: " + to_string(B)); };
        vector<Eigen::Vector3d> Rv; Rv.reserve(4);
        for (int b : ids) {
            auto [ra_deg, dec_deg] = get_ra_dec(b);
            double ra = ra_deg * CV_PI / 180.0, de = dec_deg * CV_PI / 180.0;
            Rv.emplace_back(cos(ra) * cos(de), sin(ra) * cos(de), sin(de));
        }

        // QUEST
        Eigen::Matrix3Xd bi(3, 4), ri(3, 4);
        bi.col(0) = V[chosen[0]]; bi.col(1) = V[chosen[1]];
        bi.col(2) = V[chosen[2]]; bi.col(3) = V[chosen[3]];
        ri.col(0) = Rv[0]; ri.col(1) = Rv[1]; ri.col(2) = Rv[2]; ri.col(3) = Rv[3];
        auto out = quest(bi, ri);

        cout.setf(std::ios::fixed); cout << setprecision(10);
        cout << "qopt (q1,q2,q3,q4): " << out.q(0) << ", " << out.q(1) << ", " << out.q(2) << ", " << out.q(3) << "\n";
        cout << "R =\n" << out.R << "\n";
        cout << "J = " << out.J << "\n";
        cout << "Used star indices: (" << chosen[0] << ", " << chosen[1] << ", " << chosen[2] << ", " << chosen[3] << ")\n";
        cout << "Matched BaseIDs:  (" << ids[0] << ", " << ids[1] << ", " << ids[2] << ", " << ids[3] << ")\n";

        return 0;
    }
    catch (const exception& e) {
        cerr << "Error: " << e.what() << "\n"; return 1;
    }
}
