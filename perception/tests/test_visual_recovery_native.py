"""Compile and execute VisualRecovery.h directly against a self-contained native stub harness."""
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


OPENCV_IMGPROC_STUB = r'''#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifndef CV_PI
#define CV_PI 3.1415926535897932384626433832795
#endif

constexpr int CV_8UC1 = 0;
constexpr int CV_32F = 5;
constexpr int CV_64F = 6;
constexpr int CV_64FC1 = 6;

namespace cv {

constexpr int DECOMP_CHOLESKY = 3;
constexpr int DIST_L2 = 2;

struct Point2f {
    float x = 0.f, y = 0.f;
    Point2f() = default;
    Point2f(float x_, float y_) : x(x_), y(y_) {}
    Point2f operator-(const Point2f & o) const { return {x - o.x, y - o.y}; }
    float cross(const Point2f & o) const { return x * o.y - y * o.x; }
};

struct Point3f {
    float x = 0.f, y = 0.f, z = 0.f;
    Point3f() = default;
    Point3f(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    Point3f operator-(const Point3f & o) const { return {x - o.x, y - o.y, z - o.z}; }
};

template <typename T, int N>
struct Vec {
    T val[N]{};
    Vec() = default;
    explicit Vec(const T * p) { for (int i = 0; i < N; ++i) val[i] = p[i]; }
    Vec(T a, T b) { static_assert(N == 2); val[0] = a; val[1] = b; }
    Vec(T a, T b, T c) { static_assert(N == 3); val[0] = a; val[1] = b; val[2] = c; }
    Vec(T a, T b, T c, T d) { static_assert(N == 4); val[0] = a; val[1] = b; val[2] = c; val[3] = d; }
    T & operator[](int i) { return val[i]; }
    const T & operator[](int i) const { return val[i]; }
    Vec operator+(const Vec & o) const { Vec r; for (int i = 0; i < N; ++i) r[i] = val[i] + o[i]; return r; }
    Vec operator-(const Vec & o) const { Vec r; for (int i = 0; i < N; ++i) r[i] = val[i] - o[i]; return r; }
    Vec operator-() const { Vec r; for (int i = 0; i < N; ++i) r[i] = -val[i]; return r; }
    Vec operator*(T s) const { Vec r; for (int i = 0; i < N; ++i) r[i] = val[i] * s; return r; }
    Vec & operator/=(T s) { for (int i = 0; i < N; ++i) val[i] /= s; return *this; }
    T dot(const Vec & o) const { T s = 0; for (int i = 0; i < N; ++i) s += val[i] * o[i]; return s; }
    Vec cross(const Vec & o) const {
        static_assert(N == 3);
        return {val[1] * o[2] - val[2] * o[1],
                val[2] * o[0] - val[0] * o[2],
                val[0] * o[1] - val[1] * o[0]};
    }
};

template <typename T, int N>
Vec<T, N> operator*(T s, const Vec<T, N> & v) { return v * s; }

using Vec2d = Vec<double, 2>;
using Vec3d = Vec<double, 3>;
using Vec3f = Vec<float, 3>;
using Vec4f = Vec<float, 4>;

inline double norm(const Point2f & p) { return std::hypot(double(p.x), double(p.y)); }
inline double norm(const Point3f & p) { return std::sqrt(double(p.x)*p.x + double(p.y)*p.y + double(p.z)*p.z); }
template <typename T, int N>
inline double norm(const Vec<T, N> & v) { return std::sqrt(double(v.dot(v))); }
template <typename T, int N>
inline Vec<T, N> normalize(const Vec<T, N> & v) {
    double n = norm(v);
    if (n <= 0.) return v;
    Vec<T, N> r = v;
    r /= T(n);
    return r;
}

struct Mat {
    int rows = 0, cols = 0;
    int type_ = CV_8UC1;
    int channels_ = 1;
    std::vector<unsigned char> storage;
    unsigned char * data = nullptr;

    Mat() = default;
    Mat(int r, int c, int t) { create(r, c, t); }
    Mat(int r, int c, int t, void * external) {
        create(r, c, t);
        if (external && !storage.empty()) std::memcpy(storage.data(), external, storage.size());
    }
    Mat(const Mat & o) : rows(o.rows), cols(o.cols), type_(o.type_), channels_(o.channels_), storage(o.storage) {
        data = storage.empty() ? nullptr : storage.data();
    }
    Mat & operator=(const Mat & o) {
        if (this != &o) {
            rows = o.rows; cols = o.cols; type_ = o.type_; channels_ = o.channels_; storage = o.storage;
            data = storage.empty() ? nullptr : storage.data();
        }
        return *this;
    }

    static int elemSizeFor(int t) {
        if (t == CV_8UC1) return 1;
        if (t == CV_32F) return 4;
        return 8;
    }
    void create(int r, int c, int t) {
        rows = r; cols = c; type_ = t; channels_ = 1;
        storage.assign(size_t(std::max(0, r)) * size_t(std::max(0, c)) * size_t(elemSizeFor(t)), 0);
        data = storage.empty() ? nullptr : storage.data();
    }
    bool empty() const { return rows <= 0 || cols <= 0 || storage.empty(); }
    int type() const { return type_; }
    int depth() const { return type_; }
    int channels() const { return channels_; }
    bool isContinuous() const { return true; }
    Mat clone() const { return *this; }

    template <typename T>
    T & at(int r, int c) { return reinterpret_cast<T *>(data)[r * cols + c]; }
    template <typename T>
    const T & at(int r, int c) const { return reinterpret_cast<const T *>(data)[r * cols + c]; }
    template <typename T>
    T & at(int i) { return reinterpret_cast<T *>(data)[i]; }
    template <typename T>
    const T & at(int i) const { return reinterpret_cast<const T *>(data)[i]; }
    template <typename T>
    T * ptr() { return reinterpret_cast<T *>(data); }
    template <typename T>
    const T * ptr() const { return reinterpret_cast<const T *>(data); }

    Mat colRange(int start, int end) const {
        Mat out(rows, end - start, type_);
        int es = elemSizeFor(type_);
        for (int r = 0; r < rows; ++r)
            std::memcpy(out.data + r * out.cols * es, data + (r * cols + start) * es, size_t(end - start) * es);
        return out;
    }

    struct ColProxy {
        Mat & m;
        int col;
        void operator+=(double delta) {
            for (int r = 0; r < m.rows; ++r) {
                if (m.type_ == CV_32F) m.at<float>(r, col) += float(delta);
                else if (m.type_ == CV_64F) m.at<double>(r, col) += delta;
            }
        }
    };
    ColProxy col(int c) { return ColProxy{*this, c}; }

    void convertTo(Mat & dst, int rtype) const {
        dst.create(rows, cols, rtype);
        for (int i = 0; i < rows * cols; ++i) {
            double v = (type_ == CV_64F) ? at<double>(i) : (type_ == CV_32F ? double(at<float>(i)) : double(data[i]));
            if (rtype == CV_32F) dst.at<float>(i) = float(v);
            else if (rtype == CV_64F) dst.at<double>(i) = v;
            else dst.data[i] = static_cast<unsigned char>(v);
        }
    }

    static Mat eye(int r, int c, int t) {
        Mat m(r, c, t);
        for (int i = 0; i < std::min(r, c); ++i) {
            if (t == CV_64F) m.at<double>(i, i) = 1.;
            else if (t == CV_32F) m.at<float>(i, i) = 1.f;
            else m.data[i * c + i] = 1;
        }
        return m;
    }
};

inline Mat operator*(const Mat & m, double s) {
    Mat out = m.clone();
    if (out.type_ == CV_64F) {
        for (int i = 0; i < out.rows * out.cols; ++i) out.at<double>(i) *= s;
    } else if (out.type_ == CV_32F) {
        for (int i = 0; i < out.rows * out.cols; ++i) out.at<float>(i) *= float(s);
    }
    return out;
}

inline bool checkRange(const Mat & m) {
    if (m.empty()) return false;
    if (m.type_ == CV_64F) {
        for (int i = 0; i < m.rows * m.cols; ++i)
            if (!std::isfinite(m.at<double>(i))) return false;
    } else if (m.type_ == CV_32F) {
        for (int i = 0; i < m.rows * m.cols; ++i)
            if (!std::isfinite(m.at<float>(i))) return false;
    }
    return true;
}

inline double invert(const Mat & src, Mat & dst, int = 0) {
    if (src.rows != src.cols || src.type_ != CV_64F || src.rows == 0) return 0.;
    int n = src.rows;
    dst = Mat(n, n, CV_64F);
    // Diagonal/SPD inversion sufficient for covariance matrices in tests.
    double det = 1.;
    for (int i = 0; i < n; ++i) {
        double d = src.at<double>(i, i);
        if (!std::isfinite(d) || d <= 0.) return 0.;
        dst.at<double>(i, i) = 1. / d;
        det *= d;
    }
    return det;
}

inline void fitLine(const std::vector<Point2f> &, Vec4f & line, int, double, double, double) {
    line = Vec4f(1.f, 0.f, 0.f, 0.f);
}

struct PCA {
    enum { DATA_AS_ROW = 0 };
    Mat eigenvalues;
    PCA(const Mat &, const Mat &, int) : eigenvalues(2, 1, CV_64F) {
        eigenvalues.at<double>(0) = 1.;
        eigenvalues.at<double>(1) = 1.;
    }
};

} // namespace cv
'''

OPENCV_FLANN_STUB = r'''#pragma once
#include <opencv2/imgproc.hpp>

namespace cvflann {
enum flann_algorithm_t { FLANN_INDEX_KDTREE_SINGLE = 1 };
}

namespace cv {
namespace flann {
struct IndexParams {
    void setAlgorithm(int) {}
};
struct SearchParams {
    explicit SearchParams(int = 32) {}
};
struct Index {
    Index(const Mat &, const IndexParams &) {}
    void knnSearch(const Mat & query, Mat & ids, Mat & dists, int, const SearchParams &) {
        ids = Mat(query.rows, 1, CV_32F);
        dists = Mat(query.rows, 1, CV_32F);
    }
};
} // namespace flann
} // namespace cv
'''

RTABMAP_STUB_COMMON = r'''#pragma once
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

inline void uwarnSink(const char *, ...) {}
#define UWARN(...) uwarnSink(__VA_ARGS__)

namespace rtabmap {

using ParametersMap = std::map<std::string, std::string>;

struct Parameters {
    static float defaultIcpVoxelSize() { return 0.05f; }
    static bool defaultRGBDNeighborLinkRefining() { return false; }
    static bool defaultRegForce3DoF() { return false; }
    static int defaultVisMinInliers() { return 20; }
    static float defaultRGBDOptimizeMaxError() { return 3.0f; }
    static int defaultRGBDMaxOdomCacheSize() { return 10; }
    static bool defaultRGBDOptimizeFromGraphEnd() { return false; }
    static float defaultRGBDLinearUpdate() { return 0.1f; }
    static std::string kRGBDLoopClosureReextractFeatures() { return "RGBD/LoopClosureReextractFeatures"; }
    static std::string kRGBDLinearUpdate() { return "RGBD/LinearUpdate"; }
    static std::string kRGBDOptimizeFromGraphEnd() { return "RGBD/OptimizeFromGraphEnd"; }
    static const ParametersMap & getDefaultParameters() {
        static const ParametersMap defaults{
            {"RGBD/ProximityBySpace", "true"},
            {"RGBD/ProximityByTime", "false"},
            {"RGBD/LinearUpdate", "0.1"},
            {"RGBD/AngularUpdate", "0.1"},
            {"Rtabmap/LoopThr", "0.11"},
            {"RGBD/AggressiveLoopThr", "0.0"},
            {"RGBD/LoopClosureReextractFeatures", "false"},
            {"RGBD/NeighborLinkRefining", "false"},
            {"RGBD/LoopCovLimited", "false"},
            {"RGBD/ProximityOdomGuess", "false"},
            {"Mem/UseOdomGravity", "false"},
        };
        return defaults;
    }
    static void parse(const ParametersMap & p, const std::string & k, bool & v) {
        auto it = p.find(k);
        if (it != p.end()) v = (it->second == "true" || it->second == "1");
    }
    static void parse(const ParametersMap & p, const std::string & k, int & v) {
        auto it = p.find(k);
        if (it != p.end()) v = std::stoi(it->second);
    }
    static void parse(const ParametersMap & p, const std::string & k, float & v) {
        auto it = p.find(k);
        if (it != p.end()) v = std::stof(it->second);
    }
};

class Transform {
    cv::Mat m_; // 3x4 CV_32F; empty means null
public:
    Transform() = default;
    explicit Transform(const cv::Mat & mat) : m_(mat.clone()) {}
    Transform(float x, float y, float z, float roll, float pitch, float yaw) {
        m_ = cv::Mat(3, 4, CV_32F);
        float cr = std::cos(roll), sr = std::sin(roll);
        float cp = std::cos(pitch), sp = std::sin(pitch);
        float cy = std::cos(yaw), sy = std::sin(yaw);
        m_.at<float>(0, 0) = cy * cp;
        m_.at<float>(0, 1) = cy * sp * sr - sy * cr;
        m_.at<float>(0, 2) = cy * sp * cr + sy * sr;
        m_.at<float>(0, 3) = x;
        m_.at<float>(1, 0) = sy * cp;
        m_.at<float>(1, 1) = sy * sp * sr + cy * cr;
        m_.at<float>(1, 2) = sy * sp * cr - cy * sr;
        m_.at<float>(1, 3) = y;
        m_.at<float>(2, 0) = -sp;
        m_.at<float>(2, 1) = cp * sr;
        m_.at<float>(2, 2) = cp * cr;
        m_.at<float>(2, 3) = z;
    }
    Transform(double x, double y, double z, double qx, double qy, double qz, double qw) {
        m_ = cv::Mat(3, 4, CV_32F);
        m_.at<float>(0, 0) = float(1. - 2.*(qy*qy + qz*qz));
        m_.at<float>(0, 1) = float(2.*(qx*qy - qz*qw));
        m_.at<float>(0, 2) = float(2.*(qx*qz + qy*qw));
        m_.at<float>(0, 3) = float(x);
        m_.at<float>(1, 0) = float(2.*(qx*qy + qz*qw));
        m_.at<float>(1, 1) = float(1. - 2.*(qx*qx + qz*qz));
        m_.at<float>(1, 2) = float(2.*(qy*qz - qx*qw));
        m_.at<float>(1, 3) = float(y);
        m_.at<float>(2, 0) = float(2.*(qx*qz - qy*qw));
        m_.at<float>(2, 1) = float(2.*(qy*qz + qx*qw));
        m_.at<float>(2, 2) = float(1. - 2.*(qx*qx + qy*qy));
        m_.at<float>(2, 3) = float(z);
    }
    Transform(float r11, float r12, float r13, float t1,
              float r21, float r22, float r23, float t2,
              float r31, float r32, float r33, float t3) {
        m_ = cv::Mat(3, 4, CV_32F);
        float vals[12] = {r11, r12, r13, t1, r21, r22, r23, t2, r31, r32, r33, t3};
        for (int i = 0; i < 12; ++i) m_.at<float>(i) = vals[i];
    }
    static Transform getIdentity() { return Transform(0.f, 0.f, 0.f, 0.f, 0.f, 0.f); }
    bool isNull() const { return m_.empty(); }
    bool isInvertible() const { return !isNull(); }
    void setNull() { m_ = cv::Mat(); }
    const cv::Mat & dataMatrix() const { return m_; }
    float * data() { return m_.ptr<float>(); }
    const float * data() const { return m_.ptr<float>(); }
    float r11() const { return m_.at<float>(0, 0); }
    float r12() const { return m_.at<float>(0, 1); }
    float r13() const { return m_.at<float>(0, 2); }
    float r21() const { return m_.at<float>(1, 0); }
    float r22() const { return m_.at<float>(1, 1); }
    float r23() const { return m_.at<float>(1, 2); }
    float r31() const { return m_.at<float>(2, 0); }
    float r32() const { return m_.at<float>(2, 1); }
    float r33() const { return m_.at<float>(2, 2); }
    float x() const { return m_.at<float>(0, 3); }
    float y() const { return m_.at<float>(1, 3); }
    float z() const { return m_.at<float>(2, 3); }
    Transform rotation() const {
        if (isNull()) return {};
        return Transform(r11(), r12(), r13(), 0.f, r21(), r22(), r23(), 0.f, r31(), r32(), r33(), 0.f);
    }
    void getEulerAngles(float & roll, float & pitch, float & yaw) const {
        pitch = std::asin(std::clamp(-r31(), -1.f, 1.f));
        roll = std::atan2(r32(), r33());
        yaw = std::atan2(r21(), r11());
    }
    Transform inverse() const {
        if (isNull()) return {};
        float tx = -(r11()*x() + r21()*y() + r31()*z());
        float ty = -(r12()*x() + r22()*y() + r32()*z());
        float tz = -(r13()*x() + r23()*y() + r33()*z());
        return Transform(r11(), r21(), r31(), tx, r12(), r22(), r32(), ty, r13(), r23(), r33(), tz);
    }
    Transform operator*(const Transform & o) const {
        if (isNull() || o.isNull()) return {};
        Transform r = getIdentity();
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j)
                r.m_.at<float>(i, j) = m_.at<float>(i, 0)*o.m_.at<float>(0, j) +
                                       m_.at<float>(i, 1)*o.m_.at<float>(1, j) +
                                       m_.at<float>(i, 2)*o.m_.at<float>(2, j);
            r.m_.at<float>(i, 3) = m_.at<float>(i, 0)*o.m_.at<float>(0, 3) +
                                   m_.at<float>(i, 1)*o.m_.at<float>(1, 3) +
                                   m_.at<float>(i, 2)*o.m_.at<float>(2, 3) + m_.at<float>(i, 3);
        }
        return r;
    }
    bool operator==(const Transform & o) const {
        if (isNull() != o.isNull()) return false;
        if (isNull()) return true;
        for (int i = 0; i < 12; ++i)
            if (std::abs(m_.at<float>(i) - o.m_.at<float>(i)) > 1e-6f) return false;
        return true;
    }
    bool operator!=(const Transform & o) const { return !(*this == o); }
    double getNorm() const {
        return isNull() ? 0. : std::sqrt(double(x())*x() + double(y())*y() + double(z())*z());
    }
    double getAngle(const Transform & o) const {
        if (isNull() || o.isNull()) return 0.;
        Transform rel = inverse() * o;
        double tr = std::clamp(0.5 * (double(rel.r11()) + rel.r22() + rel.r33() - 1.), -1., 1.);
        return std::acos(tr);
    }
};

struct LaserScan {
    cv::Mat data_;
    Transform local_ = Transform::getIdentity();
    int tag = 0;
    LaserScan() = default;
    explicit LaserScan(int tag_) : data_(1, 1, CV_32F), tag(tag_) {}
    bool empty() const { return data_.empty(); }
    bool is2d() const { return false; }
    int channels() const { return 3; }
    const cv::Mat & data() const { return data_; }
    int size() const { return data_.empty() ? 0 : data_.cols; }
    const Transform & localTransform() const { return local_; }
};

inline cv::Mat compressData2(const cv::Mat & raw) {
    if (raw.empty()) return {};
    int shape[3] = {raw.rows, raw.cols, raw.type()};
    cv::Mat out(1, raw.cols + 12, CV_8UC1);
    std::memcpy(out.data, raw.data, size_t(raw.cols));
    std::memcpy(out.data + raw.cols, shape, sizeof(shape));
    return out;
}

inline cv::Mat uncompressData(const cv::Mat & compressed) {
    if (compressed.cols <= 12) return {};
    return compressed.colRange(0, compressed.cols - 12);
}

struct SensorData {
    double stamp_ = 0.;
    cv::Mat image_, depth_;
    LaserScan scanRaw_, scanCompressed_;
    cv::Mat userData_;
    std::vector<cv::Point3f> kp3d_;
    int frameTag = 0;

    double stamp() const { return stamp_; }
    void setStamp(double s) { stamp_ = s; }
    const cv::Mat & imageRaw() const { return image_; }
    const cv::Mat & depthOrRightRaw() const { return depth_; }
    const LaserScan & laserScanRaw() const { return scanRaw_; }
    const LaserScan & laserScanCompressed() const { return scanCompressed_; }
    void setLaserScan(const LaserScan & s, bool = true) { scanRaw_ = s; scanCompressed_ = s; }
    const cv::Mat & userDataCompressed() const { return userData_; }
    void setUserData(const cv::Mat & d, bool = true) { userData_ = d; }
    const std::vector<cv::Point3f> & keypoints3D() const { return kp3d_; }
    void uncompressDataConst(cv::Mat *, cv::Mat *, LaserScan * scan) const {
        if (scan) *scan = scanRaw_;
    }
};

struct Link {
    enum Type {
        kNeighbor = 0,
        kGlobalClosure = 1,
        kLocalSpaceClosure = 2,
        kVirtualClosure = 5,
        kPosePrior = 7,
        kLandmark = 8,
        kGravity = 9,
        kUndef = 99
    };
    int from_ = 0, to_ = 0;
    Type type_ = kNeighbor;
    Transform t_;
    cv::Mat info_;
    Link() = default;
    Link(int from, int to, Type type, const Transform & t, const cv::Mat & info = cv::Mat::eye(6, 6, CV_64F))
        : from_(from), to_(to), type_(type), t_(t), info_(info.clone()) {}
    int from() const { return from_; }
    int to() const { return to_; }
    Type type() const { return type_; }
    const Transform & transform() const { return t_; }
    const cv::Mat & infMatrix() const { return info_; }
    bool isValid() const { return from_ != 0 && to_ != 0 && !t_.isNull() && type_ != kUndef; }
    Link inverse() const { return Link(to_, from_, type_, t_.inverse(), info_); }
};

struct Signature {
    int id_ = 0;
    double stamp_ = 0.;
    Transform pose_;
    SensorData data_;
    std::multimap<int, Link> links_;
    std::map<int, Link> landmarks_;
    std::vector<cv::Point3f> words3_;

    Signature() = default;
    Signature(int id, int, int, double stamp, const std::string &, const Transform & pose,
              const Transform &, const SensorData & data)
        : id_(id), stamp_(stamp), pose_(pose), data_(data) {}
    int id() const { return id_; }
    double getStamp() const { return stamp_; }
    const Transform & getPose() const { return pose_; }
    const std::multimap<int, Link> & getLinks() const { return links_; }
    const std::map<int, Link> & getLandmarks() const { return landmarks_; }
    const std::vector<cv::Point3f> & getWords3() const { return words3_; }
    const SensorData & sensorData() const { return data_; }
    void addLink(const Link & link) { links_.emplace(link.to(), link); }
    bool hasLink(int target, Link::Type type = Link::kUndef) const {
        auto range = links_.equal_range(target);
        for (auto it = range.first; it != range.second; ++it) {
            if (type == Link::kUndef || it->second.type() == type) return true;
        }
        return false;
    }
};

struct Statistics {
    static std::string kLoopVisual_inliers() { return "Loop/Visual_inliers/"; }
    std::map<std::string, float> data_;
    int loopClosureId_ = 0;
    int refImageId_ = 0;
    cv::Mat locCov_ = cv::Mat::eye(6, 6, CV_64F) * 0.01;
    std::map<int, Signature> sigs_;
    const std::map<std::string, float> & data() const { return data_; }
    int loopClosureId() const { return loopClosureId_; }
    int refImageId() const { return refImageId_; }
    const cv::Mat & localizationCovariance() const { return locCov_; }
    const std::map<int, Signature> & getSignaturesData() const { return sigs_; }
};

struct RegistrationInfo {
    int inliers = 0;
    std::vector<int> inliersIDs;
    cv::Mat covariance = cv::Mat::eye(6, 6, CV_64F) * 0.01;
    float icpStructuralComplexity = 0.5f;
    int icpCorrespondences = 0;
    float icpInliersRatio = 0.f;
};

struct OdometryInfo {
    bool lost = true;
    bool keyFrameAdded = false;
    int localMapSize = 0;
    int features = 0;
    std::map<int, cv::Point3f> localMap;
    RegistrationInfo reg;
};

struct MockHooks {
    int visualProcessCalls = 0;
    int visualResetCalls = 0;
    Transform lastVisualResetPose;
    bool nextVisualLost = false;
    int nextVisualInliers = 30;
    Transform nextVisualPose = Transform::getIdentity();
    bool preserveVisualLandmarks = true;

    bool icpShouldMatch = false;
    int icpMatchAnchorTag = -1;
    Transform icpMatchRelative = Transform::getIdentity();
    int icpMatchCorrespondences = 1200;
    float icpMatchRatio = 0.45f;
    std::vector<int> icpAttemptedAnchorTags;

    bool loopClosureShouldSucceed = false;
    int loopClosureAnchor = 1;
    Transform loopClosureRelative = Transform::getIdentity();
    int loopClosureInliers = 35;

    std::vector<Link> nextTipExtraLinks;
    int addLinkCalls = 0;
    int verifiedLeafFastPathCalls = 0;
    bool lastAddLinkUsedVerifiedLeaf = false;

    static MockHooks & instance() {
        static MockHooks h;
        return h;
    }
    void resetAll() { *this = MockHooks(); }
};

class Odometry {
    unsigned int frames_ = 0;
    std::map<int, cv::Point3f> map_;
    Transform origin_ = Transform::getIdentity();
public:
    virtual ~Odometry() = default;
    static Odometry * create(const ParametersMap &) { return new Odometry(); }
    unsigned int framesProcessed() const { return frames_; }
    void reset(const Transform & initial = Transform::getIdentity()) {
        ++MockHooks::instance().visualResetCalls;
        MockHooks::instance().lastVisualResetPose = initial;
        frames_ = 0;
        map_.clear();
        origin_ = initial.isNull() ? Transform::getIdentity() : initial;
    }
    Transform process(SensorData & data, OdometryInfo * info) {
        return process(data, Transform(), info, Transform());
    }
    Transform process(SensorData &, const Transform &, OdometryInfo * info, const Transform &) {
        auto & h = MockHooks::instance();
        ++h.visualProcessCalls;
        if (info) *info = OdometryInfo();
        if (frames_ == 0) {
            if (h.nextVisualLost) {
                if (info) { info->lost = true; info->features = 0; }
                return Transform();
            }
            frames_ = 1;
            map_.clear();
            for (int i = 1; i <= 30; ++i) map_[i] = cv::Point3f(float(i) * 0.1f, 0.f, 1.f);
            if (info) {
                info->lost = false;
                info->keyFrameAdded = true;
                info->localMapSize = int(map_.size());
                info->features = 100;
                info->localMap = map_;
                info->reg.inliers = 0;
                info->reg.covariance = cv::Mat::eye(6, 6, CV_64F) * 0.01;
            }
            return origin_;
        }
        if (h.nextVisualLost) {
            if (info) {
                info->lost = true;
                info->features = 100;
                info->reg.inliers = 0;
                info->localMap = map_;
                info->localMapSize = int(map_.size());
            }
            return Transform();
        }
        ++frames_;
        if (info) {
            info->lost = false;
            info->features = 100;
            info->localMap = map_;
            info->localMapSize = int(map_.size());
            info->reg.inliers = h.nextVisualInliers;
            info->reg.covariance = cv::Mat::eye(6, 6, CV_64F) * 0.01;
            for (int i = 1; i <= std::min(h.nextVisualInliers, int(map_.size())); ++i)
                info->reg.inliersIDs.push_back(i);
        }
        return h.nextVisualPose;
    }
};

class RegistrationIcp {
public:
    explicit RegistrationIcp(const ParametersMap &) {}
    Transform computeTransformation(const SensorData & from, const SensorData & to,
                                    const Transform & guess = Transform::getIdentity(),
                                    RegistrationInfo * info = nullptr) {
        auto & h = MockHooks::instance();
        if (from.laserScanRaw().tag > 0)
            h.icpAttemptedAnchorTags.push_back(from.laserScanRaw().tag);
        if (!h.icpShouldMatch) return Transform();
        if (h.icpMatchAnchorTag > 0 &&
            from.laserScanRaw().tag != h.icpMatchAnchorTag &&
            to.laserScanRaw().tag != h.icpMatchAnchorTag)
            return Transform();
        if (info) {
            info->icpStructuralComplexity = 0.5f;
            info->icpCorrespondences = h.icpMatchCorrespondences;
            info->icpInliersRatio = h.icpMatchRatio;
            info->covariance = cv::Mat::eye(6, 6, CV_64F) * 0.005;
        }
        if (to.laserScanRaw().tag == h.icpMatchAnchorTag && from.laserScanRaw().tag != h.icpMatchAnchorTag)
            return h.icpMatchRelative.inverse();
        return guess.isNull() ? h.icpMatchRelative : h.icpMatchRelative;
    }
};

struct LocalGridMaker {
    explicit LocalGridMaker(const ParametersMap &) {}
    void createLocalMap(const Signature &, cv::Mat &, cv::Mat &, cv::Mat &, cv::Point3f &) {}
};

namespace graph {
inline void computeMaxGraphErrors(const std::map<int, Transform> &, const std::multimap<int, Link> &,
                                  float & linear, float & angular, float & linearError, float & angularError) {
    linear = angular = linearError = angularError = 0.f;
}
inline std::multimap<int, Link>::const_iterator findLink(
        const std::multimap<int, Link> & links, int from, int to,
        bool checkBothWays = true, Link::Type type = Link::kUndef) {
    for (auto it = links.begin(); it != links.end(); ++it)
        if (it->second.from() == from && it->second.to() == to &&
            (type == Link::kUndef || it->second.type() == type))
            return it;
    if (checkBothWays) {
        for (auto it = links.begin(); it != links.end(); ++it)
            if (it->second.from() == to && it->second.to() == from &&
                (type == Link::kUndef || it->second.type() == type))
                return it;
    }
    return links.end();
}
} // namespace graph

struct Optimizer {
    virtual ~Optimizer() = default;
    static Optimizer * create(const ParametersMap &) { return new Optimizer(); }
    std::map<int, Transform> optimize(int, const std::map<int, Transform> & poses,
                                      const std::multimap<int, Link> &) { return poses; }
};

class Memory {
public:
    bool incremental_ = true;
    bool useOdomGravity_ = false;
    std::map<int, Signature> sigs_;
    int lastId_ = 0;
    std::vector<double> odomMaxInf_{100., 100., 100., 100., 100., 100.};

    bool isIncremental() const { return incremental_; }
    const Signature * getLastWorkingSignature() const {
        auto it = sigs_.find(lastId_);
        return it == sigs_.end() ? nullptr : &it->second;
    }
    const Signature * getSignature(int id) const {
        auto it = sigs_.find(id);
        return it == sigs_.end() ? nullptr : &it->second;
    }
    Signature * mutableSignature(int id) {
        auto it = sigs_.find(id);
        return it == sigs_.end() ? nullptr : &it->second;
    }
    std::multimap<int, Link> getLinks(int id, bool = false, bool withLandmarks = true) const {
        auto it = sigs_.find(id);
        if (it == sigs_.end()) return {};
        std::multimap<int, Link> out = it->second.getLinks();
        if (withLandmarks) {
            for (const auto & lm : it->second.getLandmarks()) out.emplace(lm.first, lm.second);
        }
        return out;
    }
    std::map<int, int> getNeighborsId(int signatureId, int = 0, int = 0, bool = true) const {
        std::map<int, int> ids;
        if (signatureId <= 0 || !sigs_.count(signatureId)) return ids;
        std::vector<int> frontier{signatureId};
        ids[signatureId] = 0;
        for (size_t idx = 0; idx < frontier.size(); ++idx) {
            int cur = frontier[idx];
            int margin = ids[cur];
            for (const auto & entry : sigs_.at(cur).getLinks()) {
                int nxt = entry.first;
                if (nxt != cur && sigs_.count(nxt) && !ids.count(nxt)) {
                    ids[nxt] = margin + 1;
                    frontier.push_back(nxt);
                }
            }
        }
        return ids;
    }
    SensorData getNodeData(int id, bool, bool, bool, bool) const {
        auto it = sigs_.find(id);
        return it == sigs_.end() ? SensorData() : it->second.sensorData();
    }
    const std::vector<double> & getOdomMaxInf() const { return odomMaxInf_; }
};

class Rtabmap {
    ParametersMap params_;
    Memory mem_;
    std::map<int, Transform> poses_;
    std::multimap<int, Link> constraints_;
    Statistics stats_;
    Transform lastLocPose_;
    int nextId_ = 1;
    int lastLocId_ = 0;
    bool newSessionPending_ = false;
public:
    int parseParametersCalls = 0;
    int processCalls = 0;
    int deleteLastLocationCalls = 0;

    void init(const ParametersMap & p) {
        params_ = p;
        bool inc = true;
        Parameters::parse(params_, "Mem/IncrementalMemory", inc);
        mem_.incremental_ = inc;
        bool useGravity = false;
        Parameters::parse(params_, "Mem/UseOdomGravity", useGravity);
        mem_.useOdomGravity_ = useGravity;
    }
    void seedExistingNode(int id, double stamp, const Transform & pose, const SensorData & data) {
        Signature s(id, 0, 0, stamp, "", pose, Transform(), data);
        if (mem_.useOdomGravity_ && !pose.isNull()) {
            Link g(id, id, Link::kGravity, pose.rotation());
            s.addLink(g);
            constraints_.emplace(id, g);
        }
        mem_.sigs_[id] = s;
        mem_.lastId_ = id;
        lastLocId_ = id;
        poses_[id] = pose;
        nextId_ = std::max(nextId_, id + 1);
    }
    const ParametersMap & getParameters() const { return params_; }
    void parseParameters(const ParametersMap & p) {
        ++parseParametersCalls;
        bool wasInc = mem_.incremental_;
        for (const auto & kv : p) params_[kv.first] = kv.second;
        bool nowInc = wasInc;
        Parameters::parse(params_, "Mem/IncrementalMemory", nowInc);
        mem_.incremental_ = nowInc;
        Parameters::parse(params_, "Mem/UseOdomGravity", mem_.useOdomGravity_);
        if (wasInc && !nowInc) {
            // Switching Mapping -> Localization
            mem_.lastId_ = 0;
        } else if (!wasInc && nowInc) {
            // Switching Localization -> Mapping clears optimized poses and starts an isolated session
            poses_.clear();
            constraints_.clear();
            newSessionPending_ = true;
        }
    }
    Memory * getMemory() { return &mem_; }
    const Memory * getMemory() const { return &mem_; }
    const std::map<int, Transform> & getLocalOptimizedPoses() const { return poses_; }
    const std::multimap<int, Link> & getLocalConstraints() const { return constraints_; }
    void setOptimizedPoses(const std::map<int, Transform> & p, const std::multimap<int, Link> & l) {
        poses_ = p;
        constraints_ = l;
    }
    void getGraph(std::map<int, Transform> & p, std::multimap<int, Link> & l, bool, bool) const {
        p = poses_;
        l = constraints_;
    }
    bool process(const SensorData & data, const Transform & odom, const cv::Mat & cov = cv::Mat(),
                 const std::vector<float> & = {}, const std::map<std::string, float> & extStats = {}) {
        ++processCalls;
        stats_ = Statistics();
        for (const auto & kv : extStats) stats_.data_[kv.first] = kv.second;
        if (!mem_.incremental_) {
            // Localization mode query
            auto & h = MockHooks::instance();
            int qid = nextId_ + 1000;
            stats_.refImageId_ = qid;
            if (h.loopClosureShouldSucceed && poses_.count(h.loopClosureAnchor)) {
                stats_.loopClosureId_ = h.loopClosureAnchor;
                stats_.data_[Statistics::kLoopVisual_inliers()] = float(h.loopClosureInliers);
                stats_.locCov_ = cv::Mat::eye(6, 6, CV_64F) * 0.01;
                lastLocPose_ = poses_.at(h.loopClosureAnchor) * h.loopClosureRelative;
                Signature q(qid, 0, 0, data.stamp(), "", Transform(), Transform(), data);
                q.addLink(Link(qid, h.loopClosureAnchor, Link::kGlobalClosure,
                               h.loopClosureRelative.inverse()));
                stats_.sigs_[qid] = q;
                poses_[qid] = lastLocPose_;
                constraints_.emplace(h.loopClosureAnchor, Link(h.loopClosureAnchor, qid, Link::kGlobalClosure, h.loopClosureRelative));
            } else {
                // Failed localization clears optimized cache when unlocalized
                poses_.clear();
                constraints_.clear();
                lastLocPose_.setNull();
            }
            return true;
        }
        int id = nextId_++;
        Signature sig(id, 0, 0, data.stamp(), "", odom, Transform(), data);
        if (mem_.useOdomGravity_ && !odom.isNull()) {
            // Mirrors RTAB-Map Memory::update() attaching Link(id, id, Link::kGravity, pose.rotation()).
            Link gravity(id, id, Link::kGravity, odom.rotation());
            sig.addLink(gravity);
            constraints_.emplace(id, gravity);
        }
        if (!newSessionPending_ && mem_.lastId_ > 0 && mem_.sigs_.count(mem_.lastId_)) {
            const auto & prev = mem_.sigs_.at(mem_.lastId_);
            Transform rel = prev.getPose().inverse() * odom;
            cv::Mat info = cv::Mat::eye(6, 6, CV_64F);
            if (!cov.empty()) cv::invert(cov, info);
            Link edge(prev.id(), id, Link::kNeighbor, rel, info);
            sig.addLink(edge.inverse());
            mem_.sigs_[prev.id()].addLink(edge);
            constraints_.emplace(prev.id(), edge);
        }
        auto & h = MockHooks::instance();
        if (!h.nextTipExtraLinks.empty()) {
            for (const auto & extra : h.nextTipExtraLinks) {
                int f = extra.from() == 0 ? id : extra.from();
                int t = extra.to() == 0 ? id : extra.to();
                sig.addLink(Link(f, t, extra.type(), extra.transform(), extra.infMatrix()));
            }
            h.nextTipExtraLinks.clear();
        }
        newSessionPending_ = false;
        mem_.sigs_[id] = sig;
        mem_.lastId_ = id;
        lastLocId_ = id;
        poses_[id] = odom;
        lastLocPose_ = odom;
        stats_.refImageId_ = id;
        return true;
    }
    const Statistics & getStatistics() const { return stats_; }
    const Transform & getLastLocalizationPose() const { return lastLocPose_; }
    int getLastLocationId() const { return lastLocId_; }
    bool isInSTM(int id) const { return mem_.sigs_.count(id) > 0; }
    bool addLink(const Link & link, bool preserveVerifiedLeaf = false) {
        auto & h = MockHooks::instance();
        ++h.addLinkCalls;
        h.lastAddLinkUsedVerifiedLeaf = false;
        auto * fromSig = mem_.mutableSignature(link.from());
        auto * toSig = mem_.mutableSignature(link.to());
        if (!fromSig || !toSig) return false;
        // Mirrors verified_leaf_core.patch in Rtabmap::addLink(..., preserveVerifiedLeaf).
        std::map<int, Transform> poses = poses_;
        std::multimap<int, Link> links;
        const Signature * tip = mem_.getSignature(link.to());
        const auto isSelfGravity = [](const Link & candidate, int id) {
            return id > 0 && candidate.isValid() && candidate.type() == Link::kGravity &&
                   candidate.from() == id && candidate.to() == id &&
                   cv::checkRange(candidate.transform().dataMatrix()) &&
                   cv::checkRange(candidate.infMatrix());
        };
        const auto tipOnlySelfGravity = [&]() {
            if (!tip) return false;
            for (const auto & entry : tip->getLinks()) {
                if (entry.first != link.to() || !isSelfGravity(entry.second, link.to()))
                    return false;
            }
            return true;
        };
        const bool isolated = preserveVerifiedLeaf && link.type() == Link::kGlobalClosure &&
                              link.to() == getLastLocationId() && isInSTM(link.to()) &&
                              tipOnlySelfGravity() && tip->getLandmarks().empty();
        const auto completeHistory = [&]() {
            const auto history = mem_.getNeighborsId(link.from(), 0, 0, true);
            if (!poses.count(link.to()) || history.count(link.to()) ||
                poses.size() != history.size() + 1 || !history.count(link.from()))
                return false;
            for (const auto & id : history) {
                if (!poses.count(id.first) || !cv::checkRange(poses.at(id.first).dataMatrix()) ||
                    !poses.at(id.first).isInvertible())
                    return false;
                for (const auto & entry : mem_.getLinks(id.first, false, true)) {
                    const Link & edge = entry.second;
                    if (entry.first == id.first && isSelfGravity(edge, id.first))
                        continue;
                    if (!edge.isValid() || !cv::checkRange(edge.transform().dataMatrix()) ||
                        !cv::checkRange(edge.infMatrix()) || edge.from() != id.first || edge.from() == edge.to() ||
                        !history.count(edge.to()) || edge.type() == Link::kVirtualClosure)
                        return false;
                    links.emplace(edge.from(), edge);
                }
            }
            size_t nonGravityConstraints = 0;
            for (const auto & entry : constraints_) {
                const Link & e = entry.second;
                if (entry.first == e.from() && isSelfGravity(e, e.from())) {
                    if (!history.count(e.from()))
                        return false;
                    continue;
                }
                ++nonGravityConstraints;
                if (graph::findLink(links, e.from(), e.to(), false, e.type()) == links.end() ||
                    graph::findLink(links, e.to(), e.from(), false, e.type()) == links.end())
                    return false;
            }
            if (links.size() != nonGravityConstraints * 2)
                return false;
            return true;
        };
        const bool leaf = isolated && completeHistory();
        if (leaf) {
            poses.at(link.to()) = poses.at(link.from()) * link.transform();
            h.lastAddLinkUsedVerifiedLeaf = true;
            ++h.verifiedLeafFastPathCalls;
        }
        fromSig->addLink(link);
        toSig->addLink(link.inverse());
        poses_ = poses;
        // Mirrors upstream Rtabmap.cpp:6275 calling Memory::getMetricConstraints(..., _constraints, false)
        // without clearing _constraints first (which also appends self-links including kGravity).
        for (const auto & kv : poses_) {
            for (const auto & entry : mem_.getLinks(kv.first, false, true)) {
                const Link & e = entry.second;
                auto existing = graph::findLink(constraints_, kv.first, entry.first);
                if (e.isValid() &&
                    (existing == constraints_.end() || existing->second.from() == existing->second.to()) &&
                    poses_.count(entry.first)) {
                    constraints_.emplace(kv.first, e);
                }
            }
        }
        return true;
    }
    void deleteLastLocation() {
        ++deleteLastLocationCalls;
        mem_.sigs_.erase(lastLocId_);
        poses_.erase(lastLocId_);
        for (auto it = constraints_.begin(); it != constraints_.end();) {
            if (it->second.from() == lastLocId_ || it->second.to() == lastLocId_)
                it = constraints_.erase(it);
            else
                ++it;
        }
    }
};

} // namespace rtabmap
'''


TEST_DRIVER_CPP = r'''
#include "VisualRecovery.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace rtabmap;

static SensorData makeFrame(double stamp, bool withImages, int scanTag,
                            const char * tag8 = nullptr, unsigned char originByte = 0, unsigned char runByte = 0) {
    SensorData d;
    d.setStamp(stamp);
    if (withImages) {
        d.image_ = cv::Mat(4, 4, CV_8UC1);
        d.depth_ = cv::Mat(4, 4, CV_32F);
    }
    if (scanTag > 0) d.setLaserScan(LaserScan(scanTag));
    if (tag8) {
        if (std::memcmp(tag8, "MOTUSCH1", 8) == 0 || std::memcmp(tag8, "MOTUSCG1", 8) == 0) {
            cv::Mat p(1, 40, CV_8UC1);
            std::memcpy(p.data, tag8, 8);
            std::memset(p.data + 8, originByte, 16);
            std::memset(p.data + 24, runByte, 16);
            d.setUserData(compressData2(p), true);
        } else if (std::memcmp(tag8, "MOTUSOD1", 8) == 0 || std::memcmp(tag8, "MOTUSOR1", 8) == 0) {
            cv::Mat p(1, 24, CV_8UC1);
            std::memcpy(p.data, tag8, 8);
            std::memset(p.data + 8, originByte ? originByte : runByte, 16);
            d.setUserData(compressData2(p), true);
        }
    }
    return d;
}

static ParametersMap defaultRgbParams() {
    ParametersMap p;
    p["RGBD/NeighborLinkRefining"] = "false";
    p["RGBD/LoopCovLimited"] = "true";
    p["RGBD/ProximityOdomGuess"] = "true";
    p["RGBD/ProximityBySpace"] = "true";
    p["RGBD/MaxOdomCacheSize"] = "10";
    p["RGBD/OptimizeMaxError"] = "3.0";
    p["Vis/MinInliers"] = "20";
    p["Mem/IncrementalMemory"] = "true";
    return p;
}

static void testDeadEstimatorResetsAfterReacquisitionWindow() {
    auto & h = MockHooks::instance();
    h.resetAll();
    auto p = defaultRgbParams();
    Rtabmap map;
    map.init(p);
    motus::VisualRecovery rec(p);
    const cv::Mat cov = cv::Mat::eye(6, 6, CV_64F) * 0.01;

    // Frames 0..2: healthy visual tracking + chassis continuity.
    for (int i = 0; i < 3; ++i) {
        h.nextVisualLost = false;
        h.nextVisualPose = Transform(float(i) * 0.2f, 0.f, 0.f, 0.f, 0.f, 0.f);
        auto d = makeFrame(1.0 + i * 0.5, true, i + 1, "MOTUSCH1", 1, 11);
        assert(rec.process(map, d, Transform(float(i) * 0.2f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        assert(rec.state() == motus::VisualRecovery::External);
    }
    assert(h.visualResetCalls == 0);

    // Frame 3 (t=2.7, age=0.7 <= 2.0): 40-deg yaw step -> F2M lost (0/20 inliers).
    // Reacquisition window is still open, so estimator_ must NOT reset yet.
    h.nextVisualLost = true;
    {
        auto d = makeFrame(2.7, true, 4, "MOTUSCH1", 1, 11);
        assert(rec.process(map, d, Transform(0.6f, 0.f, 0.f, 0.f, 0.f, 0.7f), cov));
        assert(rec.state() == motus::VisualRecovery::External);
        assert(h.visualResetCalls == 0);
    }

    // Frame 4 (t=3.5, age=1.5 <= 2.0): still inside 2.0 s window -> NOT reset yet.
    {
        auto d = makeFrame(3.5, true, 5, "MOTUSCH1", 1, 11);
        assert(rec.process(map, d, Transform(0.8f, 0.f, 0.f, 0.f, 0.f, 0.7f), cov));
        assert(h.visualResetCalls == 0);
    }

    // Frame 5 (t=4.2, age=2.2 > 2.0): window closes -> dead F2M resets cleanly at odom_.
    {
        auto d = makeFrame(4.2, true, 6, "MOTUSCH1", 1, 11);
        assert(rec.process(map, d, Transform(1.0f, 0.f, 0.f, 0.f, 0.f, 0.7f), cov));
        assert(rec.state() == motus::VisualRecovery::External);
        assert(h.visualResetCalls == 1);
        assert(std::abs(h.lastVisualResetPose.x() - 1.0f) < 1e-5f);
    }

    // Frame 6 (t=4.9): re-seeds cleanly (framesProcessed 0 -> 1); must NOT reset again.
    h.nextVisualLost = false;
    {
        auto d = makeFrame(4.9, true, 7, "MOTUSCH1", 1, 11);
        assert(rec.process(map, d, Transform(1.2f, 0.f, 0.f, 0.f, 0.f, 0.7f), cov));
        assert(h.visualResetCalls == 1);
    }

    // Frame 7 (t=5.6): full visual tracking restored!
    h.nextVisualPose = Transform(1.4f, 0.f, 0.f, 0.f, 0.f, 0.7f);
    {
        auto d = makeFrame(5.6, true, 8, "MOTUSCH1", 1, 11);
        assert(rec.process(map, d, Transform(1.4f, 0.f, 0.f, 0.f, 0.f, 0.7f), cov));
        assert(rec.visualInliers() == 30);
        assert(h.visualResetCalls == 1);
    }
}

static void testStaggeredChassisLossStillReacquiresWithinWindow() {
    auto & h = MockHooks::instance();
    h.resetAll();
    auto p = defaultRgbParams();
    Rtabmap map;
    map.init(p);
    motus::VisualRecovery rec(p);
    const cv::Mat cov = cv::Mat::eye(6, 6, CV_64F) * 0.01;

    for (int i = 0; i < 3; ++i) {
        h.nextVisualLost = false;
        h.nextVisualPose = Transform(float(i) * 0.2f, 0.f, 0.f, 0.f, 0.f, 0.f);
        auto d = makeFrame(1.0 + i * 0.5, true, i + 1, "MOTUSOD1", 0, 1);
        assert(rec.process(map, d, Transform(float(i) * 0.2f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
    }
    // Frame 3 (t=2.5): visual lost while chassis/external still present -> accepted, NOT reset.
    h.nextVisualLost = true;
    {
        auto d = makeFrame(2.5, true, 4, "MOTUSOD1", 0, 1);
        assert(rec.process(map, d, Transform(0.6f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        assert(rec.state() == motus::VisualRecovery::External);
        assert(h.visualResetCalls == 0);
    }
    // Frame 4 (t=3.0): external lost, visual matches old landmarks -> VisualTracking!
    h.nextVisualLost = false;
    h.nextVisualPose = Transform(0.8f, 0.f, 0.f, 0.f, 0.f, 0.f);
    {
        auto d = makeFrame(3.0, true, 5);
        assert(rec.process(map, d, Transform(), cov));
        assert(rec.state() == motus::VisualRecovery::VisualTracking);
        assert(map.getStatistics().data().at("Motus/VisualReacquiredInliers/") >= 20.f);
    }
}

static void testSkipsProcessVisualDuringLocalizationMode() {
    auto & h = MockHooks::instance();
    h.resetAll();
    auto p = defaultRgbParams();
    Rtabmap map;
    map.init(p);
    auto seed = makeFrame(1.0, true, 1);
    map.seedExistingNode(1, 1.0, Transform::getIdentity(), seed);
    motus::VisualRecovery rec(p);
    const cv::Mat cov = cv::Mat::eye(6, 6, CV_64F) * 0.01;

    // First cold query enters localizationMode_=true.
    h.nextVisualLost = true;
    h.loopClosureShouldSucceed = false;
    {
        auto d = makeFrame(2.0, true, 2);
        rec.process(map, d, Transform(), cov);
        assert(rec.state() == motus::VisualRecovery::Searching);
        assert(!map.getMemory()->isIncremental());
    }
    const int callsAfterEnteringLoc = h.visualProcessCalls;

    // Next 10 searching frames in localizationMode_ must NOT invoke estimator_->process().
    for (int i = 0; i < 10; ++i) {
        auto d = makeFrame(3.0 + i, true, 3 + i);
        rec.process(map, d, Transform(), cov);
        assert(rec.state() == motus::VisualRecovery::Searching);
    }
    assert(h.visualProcessCalls == callsAfterEnteringLoc);

    // When relocalizeImages succeeds (with 3D scan cross-check confirming it),
    // finishLocalization resets & seeds estimator_ cleanly, and the next frame tracks visually.
    h.loopClosureShouldSucceed = true;
    h.loopClosureAnchor = 1;
    h.loopClosureRelative = Transform(0.1f, 0.f, 0.f, 0.f, 0.f, 0.f);
    h.icpShouldMatch = true;
    h.icpMatchAnchorTag = 1;
    h.icpMatchRelative = h.loopClosureRelative;
    h.nextVisualLost = false;
    {
        auto d = makeFrame(15.0, true, 20);
        assert(rec.process(map, d, Transform(5.f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        assert(rec.state() == motus::VisualRecovery::Localized);
        assert(map.getMemory()->isIncremental());
        assert(h.visualResetCalls == 1);
        assert(h.visualProcessCalls == callsAfterEnteringLoc + 1); // Seed call in finishLocalization
    }
    // Next frame after exiting localizationMode_ resumes running processVisual normally.
    h.icpMatchAnchorTag = 20; // neighborIcp_ checks against the newly localized node (scanTag=20)
    h.icpMatchRelative = Transform(0.1f, 0.f, 0.f, 0.f, 0.f, 0.f);
    h.nextVisualPose = Transform(0.2f, 0.f, 0.f, 0.f, 0.f, 0.f);
    {
        auto d = makeFrame(15.5, true, 21);
        assert(rec.process(map, d, Transform(5.1f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        assert(rec.state() == motus::VisualRecovery::External);
        assert(h.visualProcessCalls == callsAfterEnteringLoc + 2);
        assert(rec.visualInliers() == 30);
    }
}

static void testScanOnlyResumesSameWitnessedChassisRun() {
    auto & h = MockHooks::instance();
    h.resetAll();
    auto p = defaultRgbParams();
    Rtabmap map;
    map.init(p);
    motus::VisualRecovery rec(p);
    const cv::Mat cov = cv::Mat::eye(6, 6, CV_64F) * 0.01;

    auto d0 = makeFrame(1.0, false, 1, "MOTUSCH1", 1, 11);
    assert(rec.process(map, d0, Transform(0.f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
    auto d1 = makeFrame(1.5, false, 2, "MOTUSCH1", 1, 11);
    assert(rec.process(map, d1, Transform(0.2f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));

    // Scan-only outage lasts >2 s: waitForChassis expires and clears externalRun_,
    // while localizationMode_ stays false because no RGB query was issued.
    auto dNull1 = makeFrame(2.0, false, 3);
    assert(!rec.process(map, dNull1, Transform(), cov));
    auto dNull2 = makeFrame(7.2, false, 4);
    assert(!rec.process(map, dNull2, Transform(), cov));
    assert(rec.state() == motus::VisualRecovery::Searching);
    assert(map.getMemory()->isIncremental());

    // Returning frame carries same origin=1 and same witnessed run=11 within 15 s -> resumes External!
    auto dBack = makeFrame(8.5, false, 5, "MOTUSCH1", 1, 11);
    assert(rec.process(map, dBack, Transform(2.0f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
    assert(rec.state() == motus::VisualRecovery::External);
    assert(map.getLocalOptimizedPoses().size() == 3);
}

static void testTransient654sGapWithBriefOutageStaysInMappingMode() {
    auto & h = MockHooks::instance();
    h.resetAll();
    auto p = defaultRgbParams();
    Rtabmap map;
    map.init(p);
    motus::VisualRecovery rec(p);
    const cv::Mat cov = cv::Mat::eye(6, 6, CV_64F) * 0.01;

    h.nextVisualLost = true; // Simulate already-lost F2M as observed on Bumi after Node 14
    auto d0 = makeFrame(1.0, true, 1, "MOTUSCH1", 1, 11);
    assert(rec.process(map, d0, Transform(0.f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
    auto d1 = makeFrame(1.5, true, 2, "MOTUSCH1", 1, 11);
    assert(rec.process(map, d1, Transform(0.2f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));

    // 6.54 s scan gap + 1 unlocalized frame: must waitForChassis without entering localizationMode_.
    auto dNull = makeFrame(8.04, true, 3);
    assert(!rec.process(map, dNull, Transform(), cov));
    assert(rec.state() == motus::VisualRecovery::Searching);
    assert(map.getMemory()->isIncremental());

    // 0.76 s later (within recentOutage <= 2.0 s, externalAge = 7.3 s <= 15.0 s): same witnessed run returns!
    auto dResume = makeFrame(8.80, true, 4, "MOTUSCH1", 1, 11);
    assert(rec.process(map, dResume, Transform(2.2f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
    assert(rec.state() == motus::VisualRecovery::External);
    assert(map.getMemory()->isIncremental());
    assert(map.getLocalOptimizedPoses().size() == 3);
}

static void testResumesMappingFromLocalizationModeForSameWitnessedChassisRun() {
    auto & h = MockHooks::instance();
    h.resetAll();
    auto p = defaultRgbParams();
    Rtabmap map;
    map.init(p);
    motus::VisualRecovery rec(p);
    const cv::Mat cov = cv::Mat::eye(6, 6, CV_64F) * 0.01;

    h.nextVisualLost = true;
    auto d0 = makeFrame(1.0, true, 1, "MOTUSCH1", 1, 11);
    assert(rec.process(map, d0, Transform(0.f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
    auto d1 = makeFrame(1.5, true, 2, "MOTUSCH1", 1, 11);
    assert(rec.process(map, d1, Transform(0.2f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
    const auto oldPoses = map.getLocalOptimizedPoses();

    // Multi-second outage forces beginLocalization(map) -> localizationMode_=true.
    auto dNull1 = makeFrame(2.0, true, 3);
    rec.process(map, dNull1, Transform(), cov);
    auto dNull2 = makeFrame(7.2, true, 4); // outageAge=5.2 > 2.0 and externalAge=5.7 > 5.5 -> beginLocalization
    rec.process(map, dNull2, Transform(), cov);
    assert(rec.state() == motus::VisualRecovery::Searching);
    assert(!map.getMemory()->isIncremental());
    assert(map.getParameters().at("RGBD/ProximityBySpace") == "false");

    // Robot walked 2 m away (no visual or scan overlap), then SAME origin + SAME continuous run returns within 15 s.
    auto dBack = makeFrame(8.04, true, 5, "MOTUSCH1", 1, 11);
    assert(rec.process(map, dBack, Transform(2.2f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
    assert(rec.state() == motus::VisualRecovery::External);
    assert(rec.recoveryNode() == 0 && rec.recoveryAnchor() == 0 && rec.recoveryInliers() == 0);
    assert(map.getMemory()->isIncremental());
    assert(map.getParameters().at("RGBD/ProximityBySpace") == "true");
    assert(map.getParameters().at("RGBD/MaxOdomCacheSize") == "10");
    assert(map.getLocalOptimizedPoses().size() == 3);
    for (const auto & kv : oldPoses) assert(map.getLocalOptimizedPoses().at(kv.first) == kv.second);
    assert(std::abs(rec.odom().x() - 2.2f) < 1e-5f);
    assert(map.getMemory()->getSignature(3)->hasLink(2, Link::kGlobalClosure));

    // Subsequent frame extends normally with kNeighbor link to node 3.
    auto dNext = makeFrame(8.54, true, 6, "MOTUSCH1", 1, 11);
    assert(rec.process(map, dNext, Transform(2.4f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
    assert(rec.state() == motus::VisualRecovery::External);
    assert(map.getLocalOptimizedPoses().size() == 4);
    assert(map.getMemory()->getSignature(4)->hasLink(3, Link::kNeighbor));
}

static void testSafetyInvariantsRejectUnwitnessedRunChangeDifferentOriginAndExpiredVisual() {
    auto & h = MockHooks::instance();
    const cv::Mat cov = cv::Mat::eye(6, 6, CV_64F) * 0.01;

    // 1. Same origin + NEW run token (no overlap) must stay rejected in localizationMode_,
    //    AND when overlap returns later (>15 s) even on scanMapAnchor_, matchEarlierScan recovers it!
    {
        h.resetAll();
        auto p = defaultRgbParams();
        Rtabmap map;
        map.init(p);
        motus::VisualRecovery rec(p);
        h.nextVisualLost = true;

        auto d0 = makeFrame(1.0, true, 10, "MOTUSCH1", 1, 11);
        assert(rec.process(map, d0, Transform(0.f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        auto d1 = makeFrame(1.5, true, 20, "MOTUSCH1", 1, 11);
        assert(rec.process(map, d1, Transform(0.2f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        const auto oldPoses = map.getLocalOptimizedPoses();

        // Enter localizationMode_
        auto dNull1 = makeFrame(2.0, true, 30);
        rec.process(map, dNull1, Transform(), cov);
        auto dNull2 = makeFrame(7.2, true, 31);
        rec.process(map, dNull2, Transform(), cov);
        assert(!map.getMemory()->isIncremental());

        // Same origin=1, NEW run=12, no scan overlap -> MUST NOT resume!
        auto dNewRun = makeFrame(8.0, true, 32, "MOTUSCH1", 1, 12);
        rec.process(map, dNewRun, Transform(0.5f, 0.f, 0.f, 0.f, 0.f, 0.f), cov);
        assert(rec.state() == motus::VisualRecovery::Searching);
        assert(rec.odom().isNull());
        assert(!map.getMemory()->isIncremental());
        assert(map.getLocalOptimizedPoses() == oldPoses);

        // Different origin=2, no overlap -> MUST NOT resume!
        auto dDiffOrigin = makeFrame(8.5, true, 33, "MOTUSCH1", 2, 11);
        rec.process(map, dDiffOrigin, Transform(0.5f, 0.f, 0.f, 0.f, 0.f, 0.f), cov);
        assert(rec.state() == motus::VisualRecovery::Searching);
        assert(rec.odom().isNull());
        assert(map.getLocalOptimizedPoses() == oldPoses);

        // Same origin=1, same run=11, but gap > 15 s (t=20.0, dt=18.5 > 15) -> MUST NOT blindly resume from localizationMode_!
        auto dTooOld = makeFrame(20.0, true, 34, "MOTUSCH1", 1, 11);
        rec.process(map, dTooOld, Transform(0.6f, 0.f, 0.f, 0.f, 0.f, 0.f), cov);
        assert(rec.state() == motus::VisualRecovery::Searching);
        assert(rec.odom().isNull());
        assert(map.getLocalOptimizedPoses() == oldPoses);

        // Same origin=1, NEW run=12 at t=25.0 (>15 s!) WITH geometric overlap against scanMapAnchor_ (tag=20):
        // matchEarlierScan now includes scanMapAnchor_ with sameGaugeGuess!
        h.icpShouldMatch = true;
        h.icpMatchAnchorTag = 20;
        h.icpMatchRelative = Transform(0.4f, 0.f, 0.f, 0.f, 0.f, 0.f);
        h.icpAttemptedAnchorTags.clear();
        auto dOverlap = makeFrame(25.0, false, 35, "MOTUSCH1", 1, 12);
        assert(rec.process(map, dOverlap, Transform(0.6f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        assert(rec.state() == motus::VisualRecovery::Localized);
        assert(rec.recoveryAnchor() == 2);
        assert(map.getMemory()->isIncremental());
    }

    // 2. MOTUSOD1 expired outage (>5.5 s, outageAge > 2.0 s) MUST still be rejected.
    {
        h.resetAll();
        auto p = defaultRgbParams();
        Rtabmap map;
        map.init(p);
        motus::VisualRecovery rec(p);
        h.nextVisualLost = true;

        auto d0 = makeFrame(1.0, false, 1, "MOTUSOD1", 0, 1);
        assert(rec.process(map, d0, Transform(0.f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        auto d1 = makeFrame(1.5, false, 2, "MOTUSOD1", 0, 1);
        assert(rec.process(map, d1, Transform(0.12f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        const auto oldPoses = map.getLocalOptimizedPoses();

        auto dNull = makeFrame(2.0, false, 3);
        assert(!rec.process(map, dNull, Transform(), cov));
        auto dExpired = makeFrame(7.1, false, 4, "MOTUSOD1", 0, 1);
        assert(!rec.process(map, dExpired, Transform(0.31f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        assert(rec.state() == motus::VisualRecovery::Searching);
        assert(rec.odom().isNull());
        assert(map.getLocalOptimizedPoses() == oldPoses);
    }

    // 3. Cold resume on an existing map (no externalOrigin_) MUST NOT resume without geometry.
    {
        h.resetAll();
        auto p = defaultRgbParams();
        Rtabmap map;
        map.init(p);
        map.seedExistingNode(1, 1.0, Transform::getIdentity(), makeFrame(1.0, true, 1));
        motus::VisualRecovery rec(p);
        h.nextVisualLost = true;

        auto d = makeFrame(2.0, true, 2, "MOTUSCH1", 1, 11);
        rec.process(map, d, Transform(0.1f, 0.f, 0.f, 0.f, 0.f, 0.f), cov);
        assert(rec.state() == motus::VisualRecovery::Searching);
        assert(rec.odom().isNull());
        assert(map.getLocalOptimizedPoses().size() == 1);
    }
}

static void testPreservesConfiguredProximityOdomGuessAcrossImageModeToggles() {
    auto & h = MockHooks::instance();
    const cv::Mat cov = cv::Mat::eye(6, 6, CV_64F) * 0.01;

    // Case A: Production RGB config starts with ProximityOdomGuess=true, Refining=false, LoopCovLimited=true.
    {
        h.resetAll();
        auto p = defaultRgbParams();
        Rtabmap map;
        map.init(p);
        motus::VisualRecovery rec(p);

        auto d0 = makeFrame(1.0, true, 1, "MOTUSCH1", 1, 11);
        assert(rec.process(map, d0, Transform(0.f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        assert(map.getParameters().at("RGBD/ProximityOdomGuess") == "true");
        assert(map.parseParametersCalls == 0);

        // RGB timeout frame (images=false) toggles imageMode_ -> must NOT clobber ProximityOdomGuess!
        auto d1 = makeFrame(1.5, false, 2, "MOTUSCH1", 1, 11);
        assert(rec.process(map, d1, Transform(0.2f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        assert(map.getParameters().at("RGBD/ProximityOdomGuess") == "true");
        assert(map.getParameters().at("RGBD/NeighborLinkRefining") == "false");
        assert(map.getParameters().at("RGBD/LoopCovLimited") == "true");
        assert(map.parseParametersCalls == 0);

        // RGB returns (images=true) -> ProximityOdomGuess remains true!
        auto d2 = makeFrame(2.0, true, 3, "MOTUSCH1", 1, 11);
        assert(rec.process(map, d2, Transform(0.4f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        assert(map.getParameters().at("RGBD/ProximityOdomGuess") == "true");
    }

    // Case B: Scan-only config starts with Refining=true, LoopCovLimited=false, ProximityOdomGuess=true.
    // First RGB frame enforces Refining=false, LoopCovLimited=true, while preserving ProximityOdomGuess=true.
    {
        h.resetAll();
        auto p = defaultRgbParams();
        p["RGBD/NeighborLinkRefining"] = "true";
        p["RGBD/LoopCovLimited"] = "false";
        p["RGBD/ProximityOdomGuess"] = "true";
        Rtabmap map;
        map.init(p);
        motus::VisualRecovery rec(p);

        auto d0 = makeFrame(1.0, true, 1, "MOTUSCH1", 1, 11);
        assert(rec.process(map, d0, Transform(0.f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        assert(map.getParameters().at("RGBD/NeighborLinkRefining") == "false");
        assert(map.getParameters().at("RGBD/LoopCovLimited") == "true");
        assert(map.getParameters().at("RGBD/ProximityOdomGuess") == "true");
    }

    // Case C: Explicit ProximityOdomGuess=false stays false.
    {
        h.resetAll();
        auto p = defaultRgbParams();
        p["RGBD/ProximityOdomGuess"] = "false";
        Rtabmap map;
        map.init(p);
        motus::VisualRecovery rec(p);

        auto d0 = makeFrame(1.0, false, 1, "MOTUSCH1", 1, 11);
        assert(rec.process(map, d0, Transform(0.f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        assert(map.getParameters().at("RGBD/ProximityOdomGuess") == "false");
    }
}

static void testGravitySelfLinkAllowsPromoteForScanAndImages() {
    auto & h = MockHooks::instance();
    const cv::Mat cov = cv::Mat::eye(6, 6, CV_64F) * 0.01;

    // 1. relocalizeImages() + relocalizeScan() with Mem/UseOdomGravity="true"
    //    (including a second relocalization after upstream getMetricConstraints duplicates kGravity in _constraints).
    {
        h.resetAll();
        auto p = defaultRgbParams();
        p["Mem/UseOdomGravity"] = "true";
        Rtabmap map;
        map.init(p);
        motus::VisualRecovery rec(p);
        h.nextVisualLost = true;

        auto d0 = makeFrame(1.0, true, 10, "MOTUSCH1", 1, 11);
        assert(rec.process(map, d0, Transform(0.f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        auto d1 = makeFrame(1.5, true, 20, "MOTUSCH1", 1, 11);
        assert(rec.process(map, d1, Transform(0.25f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        assert(map.getMemory()->getSignature(1)->hasLink(1, Link::kGravity));
        assert(map.getMemory()->getSignature(2)->hasLink(2, Link::kGravity));
        const auto oldPoses = map.getLocalOptimizedPoses();

        // New chassis origin triggers relocalizeScan() -> promote()!
        h.icpShouldMatch = true;
        h.icpMatchAnchorTag = 20;
        h.icpMatchRelative = Transform(0.15f, 0.f, 0.f, 0.f, 0.f, 0.f);
        auto dScanReloc = makeFrame(2.5, false, 30, "MOTUSCH1", 2, 21);
        assert(rec.process(map, dScanReloc, Transform(10.f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        assert(rec.state() == motus::VisualRecovery::Localized);
        assert(rec.recoveryAnchor() == 2);
        assert(rec.recoveryNode() == 3);
        assert(map.getMemory()->isIncremental());
        assert(map.deleteLastLocationCalls == 0);
        assert(h.lastAddLinkUsedVerifiedLeaf);
        assert(h.verifiedLeafFastPathCalls == 1);
        assert(map.getLocalOptimizedPoses().size() == 3);
        for (const auto & kv : oldPoses) assert(map.getLocalOptimizedPoses().at(kv.first) == kv.second);
        assert(map.getMemory()->getSignature(3)->hasLink(2, Link::kGlobalClosure));
        assert(map.getMemory()->getSignature(3)->hasLink(3, Link::kGravity));

        // Second origin change falls through failed scan ICP to relocalizeImages() -> promote()!
        // Note: map.getLocalConstraints() now holds duplicate kGravity self-links (matching upstream Rtabmap.cpp:6275).
        const auto posesBeforeSecond = map.getLocalOptimizedPoses();
        h.icpShouldMatch = true;
        h.icpMatchAnchorTag = 10; // Scan anchor is node 2 (tag 20), so relocalizeScan fails; image cross-check hits node 1 (tag 10).
        h.icpMatchRelative = Transform(0.1f, 0.f, 0.f, 0.f, 0.f, 0.f);
        h.loopClosureShouldSucceed = true;
        h.loopClosureAnchor = 1;
        h.loopClosureRelative = Transform(0.1f, 0.f, 0.f, 0.f, 0.f, 0.f);
        auto dImgReloc = makeFrame(4.0, true, 40, "MOTUSCH1", 3, 31);
        assert(rec.process(map, dImgReloc, Transform(25.f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        assert(rec.state() == motus::VisualRecovery::Localized);
        assert(rec.recoveryAnchor() == 1);
        assert(rec.recoveryNode() == 4);
        assert(map.getMemory()->isIncremental());
        assert(map.deleteLastLocationCalls == 0);
        assert(h.lastAddLinkUsedVerifiedLeaf);
        assert(h.verifiedLeafFastPathCalls == 2);
        assert(map.getLocalOptimizedPoses().size() == 4);
        for (const auto & kv : posesBeforeSecond) assert(map.getLocalOptimizedPoses().at(kv.first) == kv.second);
        assert(map.getMemory()->getSignature(4)->hasLink(1, Link::kGlobalClosure));
        assert(map.getMemory()->getSignature(4)->hasLink(4, Link::kGravity));

        // Subsequent frame continues mapping normally in incremental mode.
        auto dNext = makeFrame(4.5, true, 41, "MOTUSCH1", 3, 31);
        assert(rec.process(map, dNext, Transform(25.2f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        assert(rec.state() == motus::VisualRecovery::External);
        assert(map.getLocalOptimizedPoses().size() == 5);
        assert(map.getMemory()->getSignature(5)->hasLink(4, Link::kNeighbor));
        assert(map.getMemory()->getSignature(5)->hasLink(5, Link::kGravity));
    }

    // 2. Single-node map (0 binary constraints, 1 kGravity constraint) promotes cleanly via verified leaf.
    {
        h.resetAll();
        auto p = defaultRgbParams();
        p["Mem/UseOdomGravity"] = "true";
        Rtabmap map;
        map.init(p);
        map.seedExistingNode(1, 1.0, Transform::getIdentity(), makeFrame(1.0, true, 10));
        assert(map.getMemory()->getSignature(1)->hasLink(1, Link::kGravity));
        motus::VisualRecovery rec(p);
        h.nextVisualLost = true;
        h.loopClosureShouldSucceed = true;
        h.loopClosureAnchor = 1;
        h.loopClosureRelative = Transform(0.1f, 0.f, 0.f, 0.f, 0.f, 0.f);
        h.icpShouldMatch = true;
        h.icpMatchAnchorTag = 10;
        h.icpMatchRelative = h.loopClosureRelative;

        auto d = makeFrame(2.0, true, 20);
        assert(rec.process(map, d, Transform(), cov));
        assert(rec.state() == motus::VisualRecovery::Localized);
        assert(rec.recoveryAnchor() == 1 && rec.recoveryNode() == 2);
        assert(h.lastAddLinkUsedVerifiedLeaf);
        assert(map.getMemory()->getSignature(2)->hasLink(1, Link::kGlobalClosure));
        assert(map.getMemory()->getSignature(2)->hasLink(2, Link::kGravity));
    }
}

static void testGravitySelfLinkAllowsResumeWitnessedChassis() {
    auto & h = MockHooks::instance();
    h.resetAll();
    auto p = defaultRgbParams();
    p["Mem/UseOdomGravity"] = "true";
    Rtabmap map;
    map.init(p);
    motus::VisualRecovery rec(p);
    const cv::Mat cov = cv::Mat::eye(6, 6, CV_64F) * 0.01;

    h.nextVisualLost = true;
    auto d0 = makeFrame(1.0, true, 1, "MOTUSCH1", 1, 11);
    assert(rec.process(map, d0, Transform(0.f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
    auto d1 = makeFrame(1.5, true, 2, "MOTUSCH1", 1, 11);
    assert(rec.process(map, d1, Transform(0.2f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
    assert(map.getMemory()->getSignature(1)->hasLink(1, Link::kGravity));
    assert(map.getMemory()->getSignature(2)->hasLink(2, Link::kGravity));
    const auto oldPoses = map.getLocalOptimizedPoses();

    // Multi-second outage forces beginLocalization(map) -> localizationMode_=true.
    auto dNull1 = makeFrame(2.0, true, 3);
    rec.process(map, dNull1, Transform(), cov);
    auto dNull2 = makeFrame(7.2, true, 4);
    rec.process(map, dNull2, Transform(), cov);
    assert(rec.state() == motus::VisualRecovery::Searching);
    assert(!map.getMemory()->isIncremental());

    // Same origin + same continuous run returns within 15 s -> resumeWitnessedChassis() -> promote()!
    auto dBack = makeFrame(8.04, true, 5, "MOTUSCH1", 1, 11);
    assert(rec.process(map, dBack, Transform(2.2f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
    assert(rec.state() == motus::VisualRecovery::External);
    assert(map.getMemory()->isIncremental());
    assert(map.deleteLastLocationCalls == 0);
    assert(h.lastAddLinkUsedVerifiedLeaf);
    assert(h.verifiedLeafFastPathCalls == 1);
    assert(map.getLocalOptimizedPoses().size() == 3);
    for (const auto & kv : oldPoses) assert(map.getLocalOptimizedPoses().at(kv.first) == kv.second);
    assert(std::abs(rec.odom().x() - 2.2f) < 1e-5f);
    assert(map.getMemory()->getSignature(3)->hasLink(2, Link::kGlobalClosure));
    assert(map.getMemory()->getSignature(3)->hasLink(3, Link::kGravity));

    // Subsequent frame extends normally with kNeighbor + kGravity.
    auto dNext = makeFrame(8.54, true, 6, "MOTUSCH1", 1, 11);
    assert(rec.process(map, dNext, Transform(2.4f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
    assert(rec.state() == motus::VisualRecovery::External);
    assert(map.getLocalOptimizedPoses().size() == 4);
    assert(map.getMemory()->getSignature(4)->hasLink(3, Link::kNeighbor));
    assert(map.getMemory()->getSignature(4)->hasLink(4, Link::kGravity));
}

static void testGravityRejectsNonSelfAndNonGravityLinks() {
    auto & h = MockHooks::instance();
    const cv::Mat cov = cv::Mat::eye(6, 6, CV_64F) * 0.01;
    const Transform idT = Transform::getIdentity();

    struct BadLinkCase {
        Link extra;
        const char * name;
    };
    const std::vector<BadLinkCase> badCases{
        {Link(0, 1, Link::kNeighbor, idT), "opportunistic kNeighbor"},
        {Link(0, 1, Link::kGlobalClosure, idT), "opportunistic kGlobalClosure"},
        {Link(0, 0, Link::kPosePrior, idT), "self kPosePrior"},
        {Link(0, 1, Link::kGravity, idT), "non-self kGravity (from==node, to!=node)"},
        {Link(1, 0, Link::kGravity, idT), "non-self kGravity (from!=node, to==node)"},
    };

    for (const auto & bc : badCases) {
        h.resetAll();
        auto p = defaultRgbParams();
        p["Mem/UseOdomGravity"] = "true";
        Rtabmap map;
        map.init(p);
        motus::VisualRecovery rec(p);
        h.nextVisualLost = true;

        auto d0 = makeFrame(1.0, true, 10, "MOTUSCH1", 1, 11);
        assert(rec.process(map, d0, Transform(0.f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        auto d1 = makeFrame(1.5, true, 20, "MOTUSCH1", 1, 11);
        assert(rec.process(map, d1, Transform(0.2f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        const auto oldPoses = map.getLocalOptimizedPoses();

        // Inject the disallowed link onto the node created during promote() (alongside its normal kGravity self-link).
        h.icpShouldMatch = true;
        h.icpMatchAnchorTag = 20;
        h.icpMatchRelative = Transform(0.1f, 0.f, 0.f, 0.f, 0.f, 0.f);
        h.nextTipExtraLinks = {bc.extra};

        auto dBad = makeFrame(2.5, false, 30, "MOTUSCH1", 2, 21);
        assert(!rec.process(map, dBad, Transform(10.f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        assert(rec.state() == motus::VisualRecovery::Searching);
        assert(rec.odom().isNull());
        assert(!map.getMemory()->isIncremental());
        assert(map.deleteLastLocationCalls == 1);
        assert(h.addLinkCalls == 0);
        assert(map.getLocalOptimizedPoses() == oldPoses);
        (void)bc.name;
    }

    // Also verify verified_leaf_core.patch directly:
    // - history containing a kPosePrior self-link must NOT take the verified-leaf fast path.
    // - tip containing a non-self kGravity, kPosePrior, or kNeighbor must NOT take the verified-leaf fast path.
    {
        h.resetAll();
        auto p = defaultRgbParams();
        p["Mem/UseOdomGravity"] = "true";
        Rtabmap map;
        map.init(p);
        auto d0 = makeFrame(1.0, false, 1);
        assert(map.process(d0, Transform(0.f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        auto d1 = makeFrame(1.5, false, 2);
        assert(map.process(d1, Transform(0.2f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        // Attach a kPosePrior to historical node 1.
        Link prior(1, 1, Link::kPosePrior, Transform::getIdentity());
        map.getMemory()->mutableSignature(1)->addLink(prior);
        auto poses = map.getLocalOptimizedPoses();
        auto constraints = map.getLocalConstraints();
        constraints.emplace(1, prior);
        map.parseParameters({{"Mem/IncrementalMemory", "false"}});
        map.parseParameters({{"Mem/IncrementalMemory", "true"}});
        map.setOptimizedPoses(poses, constraints);
        auto dTip = makeFrame(2.0, false, 3);
        assert(map.process(dTip, Transform(0.3f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        poses.emplace(3, Transform(0.3f, 0.f, 0.f, 0.f, 0.f, 0.f));
        map.setOptimizedPoses(poses, constraints);
        assert(map.addLink(Link(2, 3, Link::kGlobalClosure, Transform(0.1f, 0.f, 0.f, 0.f, 0.f, 0.f)), true));
        assert(!h.lastAddLinkUsedVerifiedLeaf);
    }
    for (const auto & bc : badCases) {
        h.resetAll();
        auto p = defaultRgbParams();
        p["Mem/UseOdomGravity"] = "true";
        Rtabmap map;
        map.init(p);
        auto d0 = makeFrame(1.0, false, 1);
        assert(map.process(d0, Transform(0.f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        auto d1 = makeFrame(1.5, false, 2);
        assert(map.process(d1, Transform(0.2f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        auto poses = map.getLocalOptimizedPoses();
        auto constraints = map.getLocalConstraints();
        map.parseParameters({{"Mem/IncrementalMemory", "false"}});
        map.parseParameters({{"Mem/IncrementalMemory", "true"}});
        map.setOptimizedPoses(poses, constraints);
        h.nextTipExtraLinks = {bc.extra};
        auto dTip = makeFrame(2.0, false, 3);
        assert(map.process(dTip, Transform(0.3f, 0.f, 0.f, 0.f, 0.f, 0.f), cov));
        poses.emplace(3, Transform(0.3f, 0.f, 0.f, 0.f, 0.f, 0.f));
        map.setOptimizedPoses(poses, constraints);
        assert(map.addLink(Link(2, 3, Link::kGlobalClosure, Transform(0.1f, 0.f, 0.f, 0.f, 0.f, 0.f)), true));
        assert(!h.lastAddLinkUsedVerifiedLeaf);
    }
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    const std::string c = argv[1];
    if (c == "dead_estimator_resets") testDeadEstimatorResetsAfterReacquisitionWindow();
    else if (c == "staggered_chassis_reacquire") testStaggeredChassisLossStillReacquiresWithinWindow();
    else if (c == "skip_visual_in_localization") testSkipsProcessVisualDuringLocalizationMode();
    else if (c == "transient_gap_stays_mapping") testTransient654sGapWithBriefOutageStaysInMappingMode();
    else if (c == "resume_from_localization") testResumesMappingFromLocalizationModeForSameWitnessedChassisRun();
    else if (c == "scan_only_resume_witnessed_run") testScanOnlyResumesSameWitnessedChassisRun();
    else if (c == "safety_invariants") testSafetyInvariantsRejectUnwitnessedRunChangeDifferentOriginAndExpiredVisual();
    else if (c == "preserve_proximity_odom_guess") testPreservesConfiguredProximityOdomGuessAcrossImageModeToggles();
    else if (c == "gravity_promote_scan_and_images") testGravitySelfLinkAllowsPromoteForScanAndImages();
    else if (c == "gravity_resume_witnessed_chassis") testGravitySelfLinkAllowsResumeWitnessedChassis();
    else if (c == "gravity_rejects_non_self_and_non_gravity_links") testGravityRejectsNonSelfAndNonGravityLinks();
    else return 3;
    return 0;
}
'''


@pytest.fixture(scope='module')
def native_visual_recovery(tmp_path_factory):
    compiler = shutil.which('g++') or shutil.which('clang++')
    if compiler is None:
        pytest.skip('native VisualRecovery test requires a C++17 compiler')
    work = tmp_path_factory.mktemp('visual-recovery-native')
    inc = work / 'include'
    (inc / 'opencv2').mkdir(parents=True)
    (inc / 'rtabmap/core').mkdir(parents=True)
    (inc / 'rtabmap/utilite').mkdir(parents=True)
    (inc / 'opencv2/imgproc.hpp').write_text(OPENCV_IMGPROC_STUB)
    (inc / 'opencv2/flann.hpp').write_text(OPENCV_FLANN_STUB)
    (inc / 'rtabmap/core/Rtabmap.h').write_text(RTABMAP_STUB_COMMON)
    for rel in (
        'rtabmap/core/Memory.h',
        'rtabmap/core/Signature.h',
        'rtabmap/core/Graph.h',
        'rtabmap/core/Odometry.h',
        'rtabmap/core/OdometryInfo.h',
        'rtabmap/core/RegistrationIcp.h',
        'rtabmap/core/RegistrationInfo.h',
        'rtabmap/core/Compression.h',
        'rtabmap/core/Optimizer.h',
        'rtabmap/core/LocalGridMaker.h',
        'rtabmap/utilite/ULogger.h',
    ):
        (inc / rel).write_text('#pragma once\n#include <rtabmap/core/Rtabmap.h>\n')
    driver = work / 'test_driver.cpp'
    driver.write_text(TEST_DRIVER_CPP)
    binary = work / 'visual_recovery_test'
    result = subprocess.run([
        compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror',
        '-I', str(inc),
        '-I', str(ROOT / 'native/rtabmap'),
        str(driver), '-o', str(binary),
    ], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    return binary


@pytest.mark.parametrize('case', [
    'dead_estimator_resets',
    'staggered_chassis_reacquire',
    'skip_visual_in_localization',
    'transient_gap_stays_mapping',
    'resume_from_localization',
    'scan_only_resume_witnessed_run',
    'safety_invariants',
    'preserve_proximity_odom_guess',
    'gravity_promote_scan_and_images',
    'gravity_resume_witnessed_chassis',
    'gravity_rejects_non_self_and_non_gravity_links',
])
def test_visual_recovery_native_behavior(native_visual_recovery, case):
    result = subprocess.run([str(native_visual_recovery), case],
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stdout + result.stderr


def test_verified_leaf_core_patch_format_and_gravity_guards():
    import re

    patch_path = ROOT / 'native/rtabmap/verified_leaf_core.patch'
    raw = patch_path.read_bytes()
    lines = raw.splitlines(True)
    hunk_re = re.compile(rb'^@@ -(\d+),(\d+) \+(\d+),(\d+) @@\n$')

    i = 0
    hunks = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith((b'diff --git ', b'--- ', b'+++ ')):
            assert line.endswith(b'\n') and not line.endswith(b'\r\n'), f'header line {i + 1} must be LF'
            i += 1
            continue
        m = hunk_re.match(line)
        assert m, f'unexpected line {i + 1} outside hunk: {line!r}'
        expected_old, expected_new = int(m.group(2)), int(m.group(4))
        i += 1
        old_count = new_count = 0
        while i < len(lines) and not lines[i].startswith((b'diff --git ', b'--- ', b'+++ ', b'@@ ')):
            body = lines[i]
            assert body.endswith(b'\r\n'), f'hunk body line {i + 1} must preserve upstream CRLF'
            prefix = body[:1]
            assert prefix in (b' ', b'+', b'-'), f'invalid diff prefix at line {i + 1}: {body!r}'
            if prefix in (b' ', b'-'):
                old_count += 1
            if prefix in (b' ', b'+'):
                new_count += 1
            i += 1
        assert old_count == expected_old, f'hunk {hunks + 1}: old_count {old_count} != {expected_old}'
        assert new_count == expected_new, f'hunk {hunks + 1}: new_count {new_count} != {expected_new}'
        hunks += 1

    assert hunks == 4
    text = raw.decode('ascii')
    assert 'Link::kGravity' in text
    assert 'tipOnlySelfGravity' in text
    assert 'nonGravityConstraints' in text
