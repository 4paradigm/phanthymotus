// Reassemble the native occupancy grid without opening an archived DB for writing.
#include <rtabmap/core/Compression.h>
#include <rtabmap/core/LocalGrid.h>
#include <rtabmap/core/Parameters.h>
#include <rtabmap/core/global_map/OccupancyGrid.h>
#include <sqlite3.h>

#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace {
using Statement = std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)>;

// RTAB-Map allocates both an int8 grid and a four-float information grid.
// Check the real requested dimensions before either allocation, including native padding.
class GridAllocator final : public cv::MatAllocator {
public:
    cv::UMatData *allocate(int dims, const int *sizes, int type, void *data, size_t *steps,
                           cv::AccessFlag access, cv::UMatUsageFlags flags) const override {
        if (dims == 2 && static_cast<int64_t>(sizes[0])*sizes[1] > 16*1024*1024)
            throw std::runtime_error("saved occupancy grid exceeds 16 million cells");
        return cv::Mat::getStdAllocator()->allocate(dims, sizes, type, data, steps, access, flags);
    }
    bool allocate(cv::UMatData *data, cv::AccessFlag access, cv::UMatUsageFlags flags) const override {
        return cv::Mat::getStdAllocator()->allocate(data, access, flags);
    }
    void deallocate(cv::UMatData *data) const override {
        cv::Mat::getStdAllocator()->deallocate(data);
    }
};

Statement query(sqlite3 *db, const char *sql) {
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK)
        throw std::runtime_error(sqlite3_errmsg(db));
    return Statement(stmt, sqlite3_finalize);
}

cv::Mat matrix(sqlite3_stmt *stmt, int col) {
    const auto *bytes = static_cast<const unsigned char *>(sqlite3_column_blob(stmt, col));
    return bytes ? rtabmap::uncompressData(bytes, sqlite3_column_bytes(stmt, col)) : cv::Mat();
}

void exportGrid(sqlite3 *db) {
    using namespace rtabmap;
    auto admin = query(db, "SELECT opt_ids,opt_poses FROM Admin");
    if (sqlite3_step(admin.get()) != SQLITE_ROW)
        throw std::runtime_error("saved optimized graph unavailable");
    auto ids = matrix(admin.get(), 0);
    auto transforms = matrix(admin.get(), 1);
    if (ids.empty() || ids.type() != CV_32SC1 || ids.rows != 1 ||
        transforms.type() != CV_32FC1 || transforms.rows != 1 ||
        transforms.total() != 12 * ids.total())
        throw std::runtime_error("invalid saved optimized graph");
    std::map<int, Transform> poses;
    for (int i = 0; i < ids.cols; ++i)
        poses.emplace(ids.at<int>(0, i), Transform(transforms.colRange(i*12, i*12+12).reshape(1, 3)));

    auto info = query(db, "SELECT parameters FROM Info ORDER BY time_enter DESC,rowid DESC LIMIT 1");
    ParametersMap params;
    if (sqlite3_step(info.get()) == SQLITE_ROW && sqlite3_column_text(info.get(), 0))
        params = Parameters::deserialize(reinterpret_cast<const char *>(sqlite3_column_text(info.get(), 0)));

    LocalGridCache cache;
    auto cells = query(db, "SELECT id,ground_cells,obstacle_cells,empty_cells,cell_size,"
                           "view_point_x,view_point_y,view_point_z FROM Data WHERE cell_size>0");
    int rc;
    while ((rc = sqlite3_step(cells.get())) == SQLITE_ROW) {
        int id = sqlite3_column_int(cells.get(), 0);
        if (id <= 0 || !poses.count(id))
            continue;
        cv::Point3f view(sqlite3_column_double(cells.get(), 5), sqlite3_column_double(cells.get(), 6),
                         sqlite3_column_double(cells.get(), 7));
        cache.add(id, matrix(cells.get(), 1), matrix(cells.get(), 2), matrix(cells.get(), 3),
                  sqlite3_column_double(cells.get(), 4), view);
    }
    if (rc != SQLITE_DONE || !cache.size())
        throw std::runtime_error("saved local occupancy grids unavailable");
    OccupancyGrid grid(&cache, params);
    static GridAllocator allocator;
    cv::Mat::setDefaultAllocator(&allocator);
    grid.update(poses);
    float x, y;
    cv::Mat map = grid.getMap(x, y);
    if (map.empty() || map.type() != CV_8SC1)
        throw std::runtime_error("no planar occupancy grid");
    std::cout << map.cols << " " << map.rows << " " << std::setprecision(10)
              << x << " " << y << " " << grid.getCellSize() << "\n";
    for (int r = 0; r < map.rows; ++r)
        std::cout.write(reinterpret_cast<const char *>(map.ptr(r)), map.cols);
}
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    sqlite3 *db = nullptr;
    int rc = sqlite3_open_v2(argv[1], &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_URI, nullptr);
    std::unique_ptr<sqlite3, decltype(&sqlite3_close)> connection(db, sqlite3_close);
    try {
        if (rc != SQLITE_OK) throw std::runtime_error(sqlite3_errmsg(db));
        exportGrid(db);
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return std::cout.good() ? 0 : 1;
}
