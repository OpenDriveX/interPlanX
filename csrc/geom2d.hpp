// Exact IEEE-754 2D computational geometry primitives for interPlanX C++20 engine.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace interplan_fast {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kTwoPi = 6.283185307179586476925286766559;

inline double principal_value(double angle) noexcept {
    // Exact Python `(angle + pi) % (2*pi) - pi`
    const double diff = angle + kPi;
    double m = std::fmod(diff, kTwoPi);
    if (m != 0.0) {
        if (m < 0.0) m += kTwoPi;
    } else {
        m = 0.0;
    }
    return m - kPi;
}

inline double angle_diff(double a, double b) noexcept {
    return principal_value(a - b);
}

struct Vec2 {
    double x{0.0};
    double y{0.0};
};

struct Pose2D {
    double x{0.0};
    double y{0.0};
    double heading{0.0};
};

struct AABB {
    double x0{std::numeric_limits<double>::infinity()};
    double y0{std::numeric_limits<double>::infinity()};
    double x1{-std::numeric_limits<double>::infinity()};
    double y1{-std::numeric_limits<double>::infinity()};

    void expand(double x, double y) noexcept {
        if (x < x0) x0 = x;
        if (y < y0) y0 = y;
        if (x > x1) x1 = x;
        if (y > y1) y1 = y;
    }

    void expand(const AABB& o) noexcept {
        if (o.x0 < x0) x0 = o.x0;
        if (o.y0 < y0) y0 = o.y0;
        if (o.x1 > x1) x1 = o.x1;
        if (o.y1 > y1) y1 = o.y1;
    }

    bool overlaps(const AABB& o) const noexcept {
        return (x1 >= o.x0 && x0 <= o.x1 && y1 >= o.y0 && y0 <= o.y1);
    }

    bool contains(double x, double y) const noexcept {
        return x >= x0 && x <= x1 && y >= y0 && y <= y1;
    }

    double min_dist_sq(const AABB& o) const noexcept {
        double dx = 0.0;
        if (x1 < o.x0) dx = o.x0 - x1;
        else if (o.x1 < x0) dx = x0 - o.x1;
        double dy = 0.0;
        if (y1 < o.y0) dy = o.y0 - y1;
        else if (o.y1 < y0) dy = y0 - o.y1;
        return dx * dx + dy * dy;
    }

    double min_dist_sq(double px, double py) const noexcept {
        double dx = 0.0;
        if (px < x0) dx = x0 - px;
        else if (px > x1) dx = px - x1;
        double dy = 0.0;
        if (py < y0) dy = y0 - py;
        else if (py > y1) dy = py - y1;
        return dx * dx + dy * dy;
    }
};

// Oriented Bounding Box matching nuPlan OrientedBox corners order:
// 0: FRONT_LEFT, 1: REAR_LEFT, 2: REAR_RIGHT, 3: FRONT_RIGHT
struct OBB {
    double cx{0.0};
    double cy{0.0};
    double heading{0.0};
    double width{0.0};
    double length{0.0};
    double cos_h{1.0};
    double sin_h{0.0};
    double hl{0.0};
    double hw{0.0};
    Vec2 corners[4]{};
    AABB aabb{};

    static OBB make(double cx, double cy, double heading, double width, double length) noexcept {
        OBB b;
        b.cx = cx;
        b.cy = cy;
        b.heading = heading;
        b.width = width;
        b.length = length;
        b.cos_h = std::cos(heading);
        b.sin_h = std::sin(heading);
        b.hl = 0.5 * length;
        b.hw = 0.5 * width;
        const double ux = b.cos_h * b.hl;
        const double uy = b.sin_h * b.hl;
        const double vx = -b.sin_h * b.hw;
        const double vy = b.cos_h * b.hw;
        // Exact nuPlan OrientedBox corner order: FL, RL, RR, FR
        b.corners[0] = {cx + ux + vx, cy + uy + vy};  // FL
        b.corners[1] = {cx - ux + vx, cy - uy + vy};  // RL
        b.corners[2] = {cx - ux - vx, cy - uy - vy};  // RR
        b.corners[3] = {cx + ux - vx, cy + uy - vy};  // FR
        const double ex = std::abs(b.cos_h) * std::abs(b.hl) + std::abs(b.sin_h) * std::abs(b.hw);
        const double ey = std::abs(b.sin_h) * std::abs(b.hl) + std::abs(b.cos_h) * std::abs(b.hw);
        b.aabb = {cx - ex, cy - ey, cx + ex, cy + ey};
        return b;
    }

    // Direction-vector constructor (zero trig calls when unit vector (ux, uy) is already known!).
    static OBB make_dir(double cx, double cy, double ux_dir, double uy_dir, double width, double length) noexcept {
        OBB b;
        b.cx = cx;
        b.cy = cy;
        b.heading = 0.0;
        b.width = width;
        b.length = length;
        b.cos_h = ux_dir;
        b.sin_h = uy_dir;
        b.hl = 0.5 * length;
        b.hw = 0.5 * width;
        const double ux = b.cos_h * b.hl;
        const double uy = b.sin_h * b.hl;
        const double vx = -b.sin_h * b.hw;
        const double vy = b.cos_h * b.hw;
        b.corners[0] = {cx + ux + vx, cy + uy + vy};
        b.corners[1] = {cx - ux + vx, cy - uy + vy};
        b.corners[2] = {cx - ux - vx, cy - uy - vy};
        b.corners[3] = {cx + ux - vx, cy + uy - vy};
        const double ex = std::abs(b.cos_h) * std::abs(b.hl) + std::abs(b.sin_h) * std::abs(b.hw);
        const double ey = std::abs(b.sin_h) * std::abs(b.hl) + std::abs(b.cos_h) * std::abs(b.hw);
        b.aabb = {cx - ex, cy - ey, cx + ex, cy + ey};
        return b;
    }
};

inline double point_seg_dist_sq(double px, double py, double ax, double ay, double bx, double by) noexcept {
    const double dx = bx - ax;
    const double dy = by - ay;
    const double l2 = dx * dx + dy * dy;
    if (l2 <= 0.0) {
        const double ex = px - ax;
        const double ey = py - ay;
        return ex * ex + ey * ey;
    }
    double t = ((px - ax) * dx + (py - ay) * dy) / l2;
    if (t < 0.0) t = 0.0;
    else if (t > 1.0) t = 1.0;
    const double proj_x = ax + t * dx;
    const double proj_y = ay + t * dy;
    const double ex = px - proj_x;
    const double ey = py - proj_y;
    return ex * ex + ey * ey;
}

inline double orient2d(double ax, double ay, double bx, double by, double cx, double cy) noexcept {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

inline bool on_segment(double ax, double ay, double bx, double by, double px, double py) noexcept {
    return px >= std::min(ax, bx) - 1e-12 && px <= std::max(ax, bx) + 1e-12 &&
           py >= std::min(ay, by) - 1e-12 && py <= std::max(ay, by) + 1e-12;
}

inline bool seg_intersects_seg(
    double ax, double ay, double bx, double by,
    double cx, double cy, double dx, double dy) noexcept {
    if (std::max(ax, bx) < std::min(cx, dx) || std::max(cx, dx) < std::min(ax, bx) ||
        std::max(ay, by) < std::min(cy, dy) || std::max(cy, dy) < std::min(ay, by)) {
        return false;
    }
    const double o1 = orient2d(ax, ay, bx, by, cx, cy);
    const double o2 = orient2d(ax, ay, bx, by, dx, dy);
    const double o3 = orient2d(cx, cy, dx, dy, ax, ay);
    const double o4 = orient2d(cx, cy, dx, dy, bx, by);
    if (((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0)) &&
        ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0))) {
        return true;
    }
    if (o1 == 0.0 && on_segment(ax, ay, bx, by, cx, cy)) return true;
    if (o2 == 0.0 && on_segment(ax, ay, bx, by, dx, dy)) return true;
    if (o3 == 0.0 && on_segment(cx, cy, dx, dy, ax, ay)) return true;
    if (o4 == 0.0 && on_segment(cx, cy, dx, dy, bx, by)) return true;
    return false;
}

inline double seg_seg_dist_sq(
    double ax, double ay, double bx, double by,
    double cx, double cy, double dx, double dy) noexcept {
    if (seg_intersects_seg(ax, ay, bx, by, cx, cy, dx, dy)) return 0.0;
    double best = point_seg_dist_sq(ax, ay, cx, cy, dx, dy);
    best = std::min(best, point_seg_dist_sq(bx, by, cx, cy, dx, dy));
    best = std::min(best, point_seg_dist_sq(cx, cy, ax, ay, bx, by));
    best = std::min(best, point_seg_dist_sq(dx, dy, ax, ay, bx, by));
    return best;
}

inline bool point_in_obb(const OBB& b, double px, double py) noexcept {
    const double dx = px - b.cx;
    const double dy = py - b.cy;
    const double lx = dx * b.cos_h + dy * b.sin_h;
    const double ly = -dx * b.sin_h + dy * b.cos_h;
    return std::abs(lx) <= b.hl && std::abs(ly) <= b.hw;
}

inline Vec2 closest_point_on_obb(const OBB& b, double px, double py) noexcept {
    const double dx = px - b.cx;
    const double dy = py - b.cy;
    const double lx = std::clamp(dx * b.cos_h + dy * b.sin_h, -b.hl, b.hl);
    const double ly = std::clamp(-dx * b.sin_h + dy * b.cos_h, -b.hw, b.hw);
    return {b.cx + lx * b.cos_h - ly * b.sin_h, b.cy + lx * b.sin_h + ly * b.cos_h};
}

// Exact convex round-join circular sector at interior vertex c between incoming unit tangent u0 and outgoing u1.
// Points q strictly outside seg_obb[k-1] U seg_obb[k] satisfy dot(q - c, u0) >= 0 && dot(q - c, u1) <= 0.
struct JoinWedge {
    double cx{0.0}, cy{0.0};
    double u0x{0.0}, u0y{0.0};
    double u1x{0.0}, u1y{0.0};
};

inline bool wedge_contains_dir(const JoinWedge& w, double vx, double vy) noexcept {
    return (vx * w.u0x + vy * w.u0y >= 0.0) && (vx * w.u1x + vy * w.u1y <= 0.0);
}

inline Vec2 closest_point_on_seg(double px, double py, double ax, double ay, double bx, double by) noexcept {
    const double dx = bx - ax;
    const double dy = by - ay;
    const double l2 = dx * dx + dy * dy;
    if (l2 <= 0.0) return {ax, ay};
    double t = ((px - ax) * dx + (py - ay) * dy) / l2;
    if (t < 0.0) t = 0.0;
    else if (t > 1.0) t = 1.0;
    return {ax + t * dx, ay + t * dy};
}

inline double point_obb_dist_sq(const OBB& b, double px, double py) noexcept {
    const double dx = px - b.cx;
    const double dy = py - b.cy;
    const double lx = std::abs(dx * b.cos_h + dy * b.sin_h);
    const double ly = std::abs(-dx * b.sin_h + dy * b.cos_h);
    const double ox = lx > b.hl ? (lx - b.hl) : 0.0;
    const double oy = ly > b.hw ? (ly - b.hw) : 0.0;
    return ox * ox + oy * oy;
}

inline bool obb_intersects(const OBB& a, const OBB& b) noexcept {
    if (!a.aabb.overlaps(b.aabb)) return false;
    const double dx = b.cx - a.cx;
    const double dy = b.cy - a.cy;
    // Project onto a's two axes and b's two axes (exact SAT)
    const double ax0 = a.cos_h, ay0 = a.sin_h;
    const double ax1 = -a.sin_h, ay1 = a.cos_h;
    const double bx0 = b.cos_h, by0 = b.sin_h;
    const double bx1 = -b.sin_h, by1 = b.cos_h;

    const double r00 = std::abs(ax0 * bx0 + ay0 * by0);
    const double r01 = std::abs(ax0 * bx1 + ay0 * by1);
    const double r10 = std::abs(ax1 * bx0 + ay1 * by0);
    const double r11 = std::abs(ax1 * bx1 + ay1 * by1);

    return (std::abs(dx * ax0 + dy * ay0) <= a.hl + b.hl * r00 + b.hw * r01) &&
           (std::abs(dx * ax1 + dy * ay1) <= a.hw + b.hl * r10 + b.hw * r11) &&
           (std::abs(dx * bx0 + dy * by0) <= b.hl + a.hl * r00 + a.hw * r10) &&
           (std::abs(dx * bx1 + dy * by1) <= b.hw + a.hl * r01 + a.hw * r11);
}

inline double obb_distance(const OBB& a, const OBB& b) noexcept {
    if (obb_intersects(a, b)) return 0.0;
    double best_sq = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 4; ++i) {
        best_sq = std::min(best_sq, point_obb_dist_sq(b, a.corners[i].x, a.corners[i].y));
        best_sq = std::min(best_sq, point_obb_dist_sq(a, b.corners[i].x, b.corners[i].y));
    }
    return std::sqrt(best_sq);
}

inline bool seg_intersects_obb(double ax, double ay, double bx, double by, const OBB& o) noexcept {
    if (point_in_obb(o, ax, ay) || point_in_obb(o, bx, by)) return true;
    for (int i = 0; i < 4; ++i) {
        const auto& c0 = o.corners[i];
        const auto& c1 = o.corners[(i + 1) & 3];
        if (seg_intersects_seg(ax, ay, bx, by, c0.x, c0.y, c1.x, c1.y)) return true;
    }
    return false;
}

// Polygon with exterior ring + optional holes (ring is closed or open; we handle both cleanly)
// Large exterior rings (> 32 vertices, e.g. 478-vertex intersection polygons) automatically get a 16-edge chunk BVH!
struct Polygon2D {
    static constexpr uint32_t kRingChunkSz = 16;
    struct RingChunk {
        uint32_t b{0}, e{0};  // edge index range [b, e) where edge k connects ring[(k==0?n-1:k-1)] -> ring[k]
        AABB aabb{};
    };

    std::vector<Vec2> exterior;
    std::vector<std::vector<Vec2>> holes;
    std::vector<RingChunk> ext_chunks;
    AABB aabb{};

    void build_aabb() noexcept {
        aabb = AABB{};
        ext_chunks.clear();
        const size_t n = exterior.size();
        for (const auto& p : exterior) aabb.expand(p.x, p.y);
        if (n > 32) {
            ext_chunks.reserve((n + kRingChunkSz - 1) / kRingChunkSz);
            for (uint32_t b = 0; b < static_cast<uint32_t>(n); b += kRingChunkSz) {
                const uint32_t e = std::min<uint32_t>(b + kRingChunkSz, static_cast<uint32_t>(n));
                RingChunk ch{b, e, AABB{}};
                for (uint32_t i = b; i < e; ++i) {
                    const uint32_t j = (i == 0) ? static_cast<uint32_t>(n - 1) : (i - 1);
                    ch.aabb.expand(exterior[j].x, exterior[j].y);
                    ch.aabb.expand(exterior[i].x, exterior[i].y);
                }
                ext_chunks.push_back(ch);
            }
        }
    }

    static bool point_in_ring(const std::vector<Vec2>& ring, double px, double py) noexcept {
        const size_t n = ring.size();
        if (n < 3) return false;
        bool inside = false;
        for (size_t i = 0, j = n - 1; i < n; j = i++) {
            const double xi = ring[i].x, yi = ring[i].y;
            const double xj = ring[j].x, yj = ring[j].y;
            // Fast AABB guard before expensive point_seg_dist_sq boundary check
            const double minx = (xi < xj) ? xi : xj;
            const double maxx = (xi > xj) ? xi : xj;
            const double miny = (yi < yj) ? yi : yj;
            const double maxy = (yi > yj) ? yi : yj;
            if (px >= minx - 1e-11 && px <= maxx + 1e-11 && py >= miny - 1e-11 && py <= maxy + 1e-11) {
                if (point_seg_dist_sq(px, py, xi, yi, xj, yj) <= 1e-24) return true;
            }
            const bool intersect = ((yi > py) != (yj > py)) &&
                                   (px < (xj - xi) * (py - yi) / (yj - yi) + xi);
            if (intersect) inside = !inside;
        }
        return inside;
    }

    bool point_in_exterior(double px, double py) const noexcept {
        if (ext_chunks.empty()) return point_in_ring(exterior, px, py);
        const size_t n = exterior.size();
        bool inside = false;
        for (const auto& ch : ext_chunks) {
            const double x_scale = std::max(std::abs(ch.aabb.x0), std::abs(ch.aabb.x1));
            const double y_scale = std::max(std::abs(ch.aabb.y0), std::abs(ch.aabb.y1));
            const double x_tol = std::max(1e-11, 1e-11 * x_scale);
            const double y_tol = std::max(1e-11, 1e-11 * y_scale);
            if (py < ch.aabb.y0 - y_tol || py > ch.aabb.y1 + y_tol || ch.aabb.x1 + x_tol < px) continue;
            for (uint32_t i = ch.b; i < ch.e; ++i) {
                const uint32_t j = (i == 0) ? static_cast<uint32_t>(n - 1) : (i - 1);
                const double xi = exterior[i].x, yi = exterior[i].y;
                const double xj = exterior[j].x, yj = exterior[j].y;
                const double minx = (xi < xj) ? xi : xj;
                const double maxx = (xi > xj) ? xi : xj;
                const double miny = (yi < yj) ? yi : yj;
                const double maxy = (yi > yj) ? yi : yj;
                if (px >= minx - 1e-11 && px <= maxx + 1e-11 && py >= miny - 1e-11 && py <= maxy + 1e-11) {
                    if (point_seg_dist_sq(px, py, xi, yi, xj, yj) <= 1e-24) return true;
                }
                const bool intersect = ((yi > py) != (yj > py)) &&
                                       (px < (xj - xi) * (py - yi) / (yj - yi) + xi);
                if (intersect) inside = !inside;
            }
        }
        return inside;
    }

    static bool point_strictly_in_ring(const std::vector<Vec2>& ring, double px, double py) noexcept {
        const size_t n = ring.size();
        if (n < 3) return false;
        bool inside = false;
        for (size_t i = 0, j = n - 1; i < n; j = i++) {
            const double xi = ring[i].x, yi = ring[i].y;
            const double xj = ring[j].x, yj = ring[j].y;
            const double minx = (xi < xj) ? xi : xj;
            const double maxx = (xi > xj) ? xi : xj;
            const double miny = (yi < yj) ? yi : yj;
            const double maxy = (yi > yj) ? yi : yj;
            if (px >= minx - 1e-11 && px <= maxx + 1e-11 && py >= miny - 1e-11 && py <= maxy + 1e-11) {
                if (point_seg_dist_sq(px, py, xi, yi, xj, yj) <= 1e-24) return false;
            }
            const bool intersect = ((yi > py) != (yj > py)) &&
                                   (px < (xj - xi) * (py - yi) / (yj - yi) + xi);
            if (intersect) inside = !inside;
        }
        return inside;
    }

    bool contains(double px, double py) const noexcept {
        if (px < aabb.x0 - 1e-11 || px > aabb.x1 + 1e-11 || py < aabb.y0 - 1e-11 || py > aabb.y1 + 1e-11) {
            return false;
        }
        if (!point_in_exterior(px, py)) return false;
        for (const auto& h : holes) {
            if (point_strictly_in_ring(h, px, py)) return false;
        }
        return true;
    }

    double distance_to_point_bounded(double px, double py, double best_sq) const noexcept {
        if (aabb.min_dist_sq(px, py) >= best_sq) return std::sqrt(best_sq);
        if (contains(px, py)) return 0.0;
        if (!ext_chunks.empty()) {
            const size_t n = exterior.size();
            for (const auto& ch : ext_chunks) {
                if (ch.aabb.min_dist_sq(px, py) >= best_sq) continue;
                for (uint32_t i = ch.b; i < ch.e; ++i) {
                    const uint32_t j = (i == 0) ? static_cast<uint32_t>(n - 1) : (i - 1);
                    const double d2 = point_seg_dist_sq(px, py, exterior[j].x, exterior[j].y, exterior[i].x, exterior[i].y);
                    if (d2 < best_sq) best_sq = d2;
                }
            }
        } else {
            const size_t n = exterior.size();
            for (size_t i = 0, j = n - 1; i < n; j = i++) {
                const double d2 = point_seg_dist_sq(px, py, exterior[j].x, exterior[j].y, exterior[i].x, exterior[i].y);
                if (d2 < best_sq) best_sq = d2;
            }
        }
        for (const auto& h : holes) {
            const size_t n = h.size();
            if (n < 2) continue;
            for (size_t i = 0, j = n - 1; i < n; j = i++) {
                const double d2 = point_seg_dist_sq(px, py, h[j].x, h[j].y, h[i].x, h[i].y);
                if (d2 < best_sq) best_sq = d2;
            }
        }
        return std::sqrt(best_sq);
    }

    double distance_to_point(double px, double py) const noexcept {
        return distance_to_point_bounded(px, py, std::numeric_limits<double>::infinity());
    }

    bool disk_intersects(double px, double py, double r) const noexcept {
        if (px + r < aabb.x0 || px - r > aabb.x1 || py + r < aabb.y0 || py - r > aabb.y1) return false;
        if (contains(px, py)) return true;
        const double r2 = r * r;
        if (!ext_chunks.empty()) {
            const size_t n = exterior.size();
            for (const auto& ch : ext_chunks) {
                if (ch.aabb.min_dist_sq(px, py) > r2) continue;
                for (uint32_t i = ch.b; i < ch.e; ++i) {
                    const uint32_t j = (i == 0) ? static_cast<uint32_t>(n - 1) : (i - 1);
                    if (point_seg_dist_sq(px, py, exterior[j].x, exterior[j].y, exterior[i].x, exterior[i].y) <= r2) {
                        return true;
                    }
                }
            }
        } else {
            const size_t n = exterior.size();
            for (size_t i = 0, j = n - 1; i < n; j = i++) {
                if (point_seg_dist_sq(px, py, exterior[j].x, exterior[j].y, exterior[i].x, exterior[i].y) <= r2) {
                    return true;
                }
            }
        }
        for (const auto& h : holes) {
            const size_t n = h.size();
            if (n < 2) continue;
            for (size_t i = 0, j = n - 1; i < n; j = i++) {
                if (point_seg_dist_sq(px, py, h[j].x, h[j].y, h[i].x, h[i].y) <= r2) return true;
            }
        }
        return false;
    }

    bool wedge_intersects(const JoinWedge& w, double r) const noexcept {
        if (w.cx + r < aabb.x0 || w.cx - r > aabb.x1 || w.cy + r < aabb.y0 || w.cy - r > aabb.y1) return false;
        if (contains(w.cx, w.cy)) return true;
        const double r2 = r * r;
        const size_t en = exterior.size();
        auto check_seg = [&](double ax, double ay, double bx, double by) noexcept -> bool {
            const Vec2 q = closest_point_on_seg(w.cx, w.cy, ax, ay, bx, by);
            const double vx = q.x - w.cx;
            const double vy = q.y - w.cy;
            return (vx * vx + vy * vy <= r2) && wedge_contains_dir(w, vx, vy);
        };
        if (!ext_chunks.empty()) {
            for (const auto& ch : ext_chunks) {
                if (ch.aabb.min_dist_sq(w.cx, w.cy) > r2) continue;
                for (uint32_t i = ch.b; i < ch.e; ++i) {
                    const uint32_t j = (i == 0) ? static_cast<uint32_t>(en - 1) : (i - 1);
                    if (check_seg(exterior[j].x, exterior[j].y, exterior[i].x, exterior[i].y)) return true;
                }
            }
        } else {
            for (size_t i = 0, j = en - 1; i < en; j = i++) {
                if (check_seg(exterior[j].x, exterior[j].y, exterior[i].x, exterior[i].y)) return true;
            }
        }
        for (const auto& h : holes) {
            const size_t hn = h.size();
            if (hn < 2) continue;
            for (size_t i = 0, j = hn - 1; i < hn; j = i++) {
                if (check_seg(h[j].x, h[j].y, h[i].x, h[i].y)) return true;
            }
        }
        return false;
    }

    double wedge_distance_bounded(const JoinWedge& w, double r, double best_d) const noexcept {
        const double lim = best_d + r;
        if (aabb.min_dist_sq(w.cx, w.cy) >= lim * lim) return best_d;
        if (contains(w.cx, w.cy)) return 0.0;
        double best = best_d;
        const size_t en = exterior.size();
        auto check_seg = [&](double ax, double ay, double bx, double by) noexcept {
            const Vec2 q = closest_point_on_seg(w.cx, w.cy, ax, ay, bx, by);
            const double vx = q.x - w.cx;
            const double vy = q.y - w.cy;
            if (!wedge_contains_dir(w, vx, vy)) return;
            const double d = std::max(0.0, std::hypot(vx, vy) - r);
            if (d < best) best = d;
        };
        if (!ext_chunks.empty()) {
            for (const auto& ch : ext_chunks) {
                const double cl = best + r;
                if (ch.aabb.min_dist_sq(w.cx, w.cy) >= cl * cl) continue;
                for (uint32_t i = ch.b; i < ch.e; ++i) {
                    const uint32_t j = (i == 0) ? static_cast<uint32_t>(en - 1) : (i - 1);
                    check_seg(exterior[j].x, exterior[j].y, exterior[i].x, exterior[i].y);
                    if (best == 0.0) return 0.0;
                }
            }
        } else {
            for (size_t i = 0, j = en - 1; i < en; j = i++) {
                check_seg(exterior[j].x, exterior[j].y, exterior[i].x, exterior[i].y);
                if (best == 0.0) return 0.0;
            }
        }
        for (const auto& h : holes) {
            const size_t hn = h.size();
            if (hn < 2) continue;
            for (size_t i = 0, j = hn - 1; i < hn; j = i++) {
                check_seg(h[j].x, h[j].y, h[i].x, h[i].y);
                if (best == 0.0) return 0.0;
            }
        }
        return best;
    }

    bool intersects_obb(const OBB& b) const noexcept {
        if (!aabb.overlaps(b.aabb)) return false;
        for (int i = 0; i < 4; ++i) {
            if (contains(b.corners[i].x, b.corners[i].y)) return true;
        }
        if (!exterior.empty() && point_in_obb(b, exterior[0].x, exterior[0].y)) return true;
        if (!ext_chunks.empty()) {
            const size_t n = exterior.size();
            for (const auto& ch : ext_chunks) {
                if (!ch.aabb.overlaps(b.aabb)) continue;
                for (uint32_t i = ch.b; i < ch.e; ++i) {
                    const uint32_t j = (i == 0) ? static_cast<uint32_t>(n - 1) : (i - 1);
                    if (seg_intersects_obb(exterior[j].x, exterior[j].y, exterior[i].x, exterior[i].y, b)) return true;
                }
            }
        } else {
            const size_t n = exterior.size();
            for (size_t i = 0, j = n - 1; i < n; j = i++) {
                if (seg_intersects_obb(exterior[j].x, exterior[j].y, exterior[i].x, exterior[i].y, b)) return true;
            }
        }
        for (const auto& h : holes) {
            const size_t hn = h.size();
            for (size_t i = 0, j = hn - 1; i < hn; j = i++) {
                if (seg_intersects_obb(h[j].x, h[j].y, h[i].x, h[i].y, b)) return true;
            }
        }
        return false;
    }

    double distance_to_obb_bounded(const OBB& b, double best_sq) const noexcept {
        if (!(best_sq > 0.0)) return 0.0;
        if (aabb.min_dist_sq(b.aabb) >= best_sq) return std::sqrt(best_sq);
        if (intersects_obb(b)) return 0.0;
        for (int i = 0; i < 4; ++i) {
            const double d = distance_to_point_bounded(b.corners[i].x, b.corners[i].y, best_sq);
            const double d2 = d * d;
            if (d2 < best_sq) best_sq = d2;
        }
        if (!ext_chunks.empty()) {
            for (const auto& ch : ext_chunks) {
                if (ch.aabb.min_dist_sq(b.aabb) >= best_sq) continue;
                for (uint32_t i = ch.b; i < ch.e; ++i) {
                    const double d2 = point_obb_dist_sq(b, exterior[i].x, exterior[i].y);
                    if (d2 < best_sq) best_sq = d2;
                }
            }
        } else {
            for (const auto& p : exterior) {
                const double d2 = point_obb_dist_sq(b, p.x, p.y);
                if (d2 < best_sq) best_sq = d2;
            }
        }
        for (const auto& h : holes) {
            for (const auto& p : h) {
                const double d2 = point_obb_dist_sq(b, p.x, p.y);
                if (d2 < best_sq) best_sq = d2;
            }
        }
        return std::sqrt(best_sq);
    }

    double distance_to_obb(const OBB& b) const noexcept {
        return distance_to_obb_bounded(b, std::numeric_limits<double>::infinity());
    }

    bool intersects_polyline(const std::vector<Vec2>& pts) const noexcept {
        if (pts.empty()) return false;
        AABB pa{};
        for (const auto& p : pts) pa.expand(p.x, p.y);
        if (!aabb.overlaps(pa)) return false;
        for (const auto& p : pts) {
            if (contains(p.x, p.y)) return true;
        }
        const size_t en = exterior.size();
        for (size_t k = 0; k + 1 < pts.size(); ++k) {
            for (size_t i = 0, j = en - 1; i < en; j = i++) {
                if (seg_intersects_seg(pts[k].x, pts[k].y, pts[k + 1].x, pts[k + 1].y,
                                       exterior[j].x, exterior[j].y, exterior[i].x, exterior[i].y)) {
                    return true;
                }
            }
            for (const auto& h : holes) {
                const size_t hn = h.size();
                if (hn < 2) continue;
                for (size_t i = 0, j = hn - 1; i < hn; j = i++) {
                    if (seg_intersects_seg(pts[k].x, pts[k].y, pts[k + 1].x, pts[k + 1].y,
                                           h[j].x, h[j].y, h[i].x, h[i].y)) {
                        return true;
                    }
                }
            }
        }
        return false;
    }
};

struct Polyline2D {
    static constexpr uint32_t kChunkSz = 16;
    struct Chunk {
        uint32_t b{0}, e{0};  // segment indices [b, e)
        AABB aabb{};
    };

    std::vector<Vec2> pts;
    std::vector<double> cum_s;
    std::vector<double> headings;      // discrete_path heading at each vertex (nuPlan convention)
    std::vector<double> unwrapped_h;   // np.unwrap(headings) for InterpolatedPath
    std::vector<Chunk> chunks;
    double total_length{0.0};
    double curvature_at_0{0.0};
    AABB aabb{};

    void finalize() {
        const size_t n = pts.size();
        cum_s.resize(n);
        headings.resize(n);
        unwrapped_h.resize(n);
        chunks.clear();
        aabb = AABB{};
        if (n == 0) {
            total_length = 0.0;
            curvature_at_0 = 0.0;
            return;
        }
        cum_s[0] = 0.0;
        aabb.expand(pts[0].x, pts[0].y);
        for (size_t i = 1; i < n; ++i) {
            aabb.expand(pts[i].x, pts[i].y);
            const double dx = pts[i].x - pts[i - 1].x;
            const double dy = pts[i].y - pts[i - 1].y;
            cum_s[i] = cum_s[i - 1] + std::hypot(dx, dy);
        }
        total_length = cum_s.back();
        if (n > 32) {
            const uint32_t nseg = static_cast<uint32_t>(n - 1);
            chunks.reserve((nseg + kChunkSz - 1) / kChunkSz);
            for (uint32_t b = 0; b < nseg; b += kChunkSz) {
                const uint32_t e = std::min<uint32_t>(b + kChunkSz, nseg);
                Chunk ch{b, e, AABB{}};
                for (uint32_t i = b; i <= e; ++i) ch.aabb.expand(pts[i].x, pts[i].y);
                chunks.push_back(ch);
            }
        }
        if (n == 1) {
            headings[0] = 0.0;
            unwrapped_h[0] = 0.0;
            curvature_at_0 = 0.0;
            return;
        }
        // Match nuPlan extract_discrete_polyline heading convention:
        // For i < n-1: atan2(pts[i+1].y - pts[i].y, pts[i+1].x - pts[i].x); for last: same as n-2.
        for (size_t i = 0; i + 1 < n; ++i) {
            headings[i] = std::atan2(pts[i + 1].y - pts[i].y, pts[i + 1].x - pts[i].x);
        }
        headings[n - 1] = headings[n - 2];
        unwrapped_h[0] = headings[0];
        for (size_t i = 1; i < n; ++i) {
            double dh = headings[i] - headings[i - 1];
            while (dh > kPi) dh -= kTwoPi;
            while (dh < -kPi) dh += kTwoPi;
            unwrapped_h[i] = unwrapped_h[i - 1] + dh;
        }
        // Match nuPlan estimate_curvature_along_path at arc_length=0 (distance_for_curvature_estimation = 2.0m)
        curvature_at_0 = compute_curvature_at(0.0, 2.0);
    }

    double project(double px, double py) const noexcept {
        const size_t n = pts.size();
        if (n < 2) return 0.0;
        double best_d2 = std::numeric_limits<double>::infinity();
        double best_s = 0.0;
        size_t best_seg = n;
        auto scan_range = [&](size_t b, size_t e) noexcept {
            for (size_t i = b; i < e; ++i) {
                const double ax = pts[i].x, ay = pts[i].y;
                const double dx = pts[i + 1].x - ax;
                const double dy = pts[i + 1].y - ay;
                const double l2 = dx * dx + dy * dy;
                double t = 0.0;
                if (l2 > 0.0) {
                    t = ((px - ax) * dx + (py - ay) * dy) / l2;
                    if (t < 0.0) t = 0.0;
                    else if (t > 1.0) t = 1.0;
                }
                const double ex = px - (ax + t * dx);
                const double ey = py - (ay + t * dy);
                const double d2 = ex * ex + ey * ey;
                if (d2 < best_d2 || (d2 == best_d2 && i < best_seg)) {
                    best_d2 = d2;
                    best_s = cum_s[i] + t * (cum_s[i + 1] - cum_s[i]);
                    best_seg = i;
                }
            }
        };
        if (chunks.empty()) {
            scan_range(0, n - 1);
            return best_s;
        }
        size_t seed_ci = 0;
        double seed_d2 = chunks[0].aabb.min_dist_sq(px, py);
        for (size_t ci = 1; ci < chunks.size(); ++ci) {
            const double cd2 = chunks[ci].aabb.min_dist_sq(px, py);
            if (cd2 < seed_d2) { seed_d2 = cd2; seed_ci = ci; }
        }
        scan_range(chunks[seed_ci].b, chunks[seed_ci].e);
        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            if (ci == seed_ci) continue;
            if (chunks[ci].aabb.min_dist_sq(px, py) > best_d2) continue;
            scan_range(chunks[ci].b, chunks[ci].e);
        }
        return best_s;
    }

    Vec2 interpolate_xy(double s) const noexcept {
        const size_t n = pts.size();
        if (n == 0) return {0.0, 0.0};
        if (n == 1 || s <= 0.0) return pts[0];
        if (s >= total_length) return pts.back();
        auto it = std::upper_bound(cum_s.begin(), cum_s.end(), s);
        size_t i = (it == cum_s.begin()) ? 0 : static_cast<size_t>((it - cum_s.begin()) - 1);
        if (i + 1 >= n) i = n - 2;
        const double seg = cum_s[i + 1] - cum_s[i];
        const double t = (seg > 0.0) ? std::clamp((s - cum_s[i]) / seg, 0.0, 1.0) : 0.0;
        return {pts[i].x + t * (pts[i + 1].x - pts[i].x), pts[i].y + t * (pts[i + 1].y - pts[i].y)};
    }

    // Exact NuPlanPolylineMapObject.get_nearest_pose_from_position (distance_for_heading_estimation = 0.5m)
    Pose2D nearest_pose(double px, double py, double dist_hdg = 0.5) const noexcept {
        if (pts.empty()) return {0.0, 0.0, 0.0};
        const double s = project(px, py);
        const Vec2 p0 = interpolate_xy(s);
        const Vec2 p2 = interpolate_xy(s + dist_hdg);
        if (p0.x == p2.x && p0.y == p2.y) {
            const Vec2 p1 = interpolate_xy(s - dist_hdg);
            return {p0.x, p0.y, std::atan2(p0.y - p1.y, p0.x - p1.x)};
        }
        return {p0.x, p0.y, std::atan2(p2.y - p0.y, p2.x - p0.x)};
    }

    // Exact InterpolatedPath.get_state_at_progress (linear interp on x, y, unwrapped heading -> principal_value)
    Pose2D interp_pose(double s) const noexcept {
        const size_t n = pts.size();
        if (n == 0) return {0.0, 0.0, 0.0};
        if (n == 1 || s <= cum_s[0]) return {pts[0].x, pts[0].y, principal_value(unwrapped_h[0])};
        if (s >= cum_s.back()) return {pts.back().x, pts.back().y, principal_value(unwrapped_h.back())};
        auto it = std::upper_bound(cum_s.begin(), cum_s.end(), s);
        size_t i = (it == cum_s.begin()) ? 0 : static_cast<size_t>((it - cum_s.begin()) - 1);
        if (i + 1 >= n) i = n - 2;
        const double seg = cum_s[i + 1] - cum_s[i];
        const double t = (seg > 0.0) ? std::clamp((s - cum_s[i]) / seg, 0.0, 1.0) : 0.0;
        const double x = pts[i].x + t * (pts[i + 1].x - pts[i].x);
        const double y = pts[i].y + t * (pts[i + 1].y - pts[i].y);
        const double h = unwrapped_h[i] + t * (unwrapped_h[i + 1] - unwrapped_h[i]);
        return {x, y, principal_value(h)};
    }

    // Exact NuPlanPolylineMapObject.get_curvature_at_arc_length (3-point Menger curvature, d = 2.0m)
    double compute_curvature_at(double arc_length, double d = 2.0) const noexcept {
        if (pts.size() < 2 || total_length <= 0.0) return 0.0;
        const double two_d = 2.0 * d;
        double s1 = 0.0, s2 = 0.0, s3 = 0.0;
        if (total_length < two_d) {
            s1 = 0.0; s2 = 0.5 * total_length; s3 = total_length;
        } else if (arc_length - d < 0.0) {
            s1 = 0.0; s2 = d; s3 = two_d;
        } else if (total_length < arc_length + d) {
            s1 = total_length - two_d; s2 = total_length - d; s3 = total_length;
        } else {
            s1 = arc_length - d; s2 = arc_length; s3 = arc_length + d;
        }
        const Vec2 p1 = interpolate_xy(s1);
        const Vec2 p2 = interpolate_xy(s2);
        const Vec2 p3 = interpolate_xy(s3);
        const double v12x = p2.x - p1.x, v12y = p2.y - p1.y;
        const double v23x = p3.x - p2.x, v23y = p3.y - p2.y;
        const double v13x = p3.x - p1.x, v13y = p3.y - p1.y;
        const double cross = v12x * v13y - v12y * v13x;
        if (4.0 * cross * cross < 1e-6) return 0.0;
        const double a = std::hypot(v12x, v12y);
        const double b = std::hypot(v23x, v23y);
        const double c = std::hypot(v13x, v13y);
        const double den = a * b * c;
        if (std::abs(den) <= 1e-8) return 0.0;
        return (2.0 * cross) / den;
    }

    // Trim polyline points to [s0, s1] matching nuPlan trim_path / InterpolatedPath._fast_trim_xy
    void trim_xy(double s0, double s1, std::vector<Vec2>& out) const {
        out.clear();
        const size_t n = pts.size();
        if (n == 0) return;
        if (n == 1) {
            out.push_back(pts[0]);
            out.push_back(pts[0]);
            return;
        }
        const double lo = cum_s.front();
        const double hi = cum_s.back();
        s0 = std::clamp(s0, lo, hi);
        s1 = std::clamp(s1, lo, hi);
        auto it_front = std::upper_bound(cum_s.begin(), cum_s.end(), s0);
        if (it_front == cum_s.end()) {
            out.push_back(pts[n - 2]);
            out.push_back(pts[n - 1]);
            return;
        }
        auto it_tail = std::lower_bound(cum_s.begin(), cum_s.end(), s1);
        if (it_tail == cum_s.begin()) {
            out.push_back(pts[0]);
            out.push_back(pts[1]);
            return;
        }
        out.push_back(interpolate_xy(s0));
        for (auto it = it_front; it < it_tail; ++it) {
            out.push_back(pts[static_cast<size_t>(it - cum_s.begin())]);
        }
        out.push_back(interpolate_xy(s1));
    }
};

// Analytical polyline corridor: flat-capped (IDM agent) or square-capped (IDM planner)
// For a polyline P_0..P_{m-1} buffered by half_w:
//   - Each segment [P_i, P_{i+1}] is a flat-capped OBB (length |P_{i+1}-P_i|, width 2*half_w)
//   - Interior vertices P_1..P_{m-2} have round join disks of radius half_w
//   - If square_caps: P_0 and P_{m-1} extend by half_w along first/last segment tangent!
struct CorridorSeg {
    OBB obb;
};

inline bool disk_intersects_obb(double cx, double cy, double r, const OBB& b) noexcept {
    if (cx + r < b.aabb.x0 || cx - r > b.aabb.x1 || cy + r < b.aabb.y0 || cy - r > b.aabb.y1) return false;
    return point_obb_dist_sq(b, cx, cy) <= r * r;
}

inline bool wedge_intersects_obb(const JoinWedge& w, double r, const OBB& b) noexcept {
    if (w.cx + r < b.aabb.x0 || w.cx - r > b.aabb.x1 || w.cy + r < b.aabb.y0 || w.cy - r > b.aabb.y1) return false;
    const Vec2 p = closest_point_on_obb(b, w.cx, w.cy);
    const double vx = p.x - w.cx;
    const double vy = p.y - w.cy;
    return (vx * vx + vy * vy <= r * r) && wedge_contains_dir(w, vx, vy);
}

inline double wedge_distance_to_obb(const JoinWedge& w, double r, const OBB& b) noexcept {
    const Vec2 p = closest_point_on_obb(b, w.cx, w.cy);
    const double vx = p.x - w.cx;
    const double vy = p.y - w.cy;
    if (!wedge_contains_dir(w, vx, vy)) return std::numeric_limits<double>::infinity();
    return std::max(0.0, std::hypot(vx, vy) - r);
}

inline bool disk_intersects_poly(double cx, double cy, double r, const Polygon2D& p) noexcept {
    return p.disk_intersects(cx, cy, r);
}

inline bool corridor_pts_intersects_obb(
    const std::vector<Vec2>& pts, double half_w, bool square_caps, const OBB& target) noexcept {
    const size_t n = pts.size();
    if (n < 2) return false;
    size_t last_valid_i = n;
    for (size_t k = n - 1; k-- > 0;) {
        if (std::hypot(pts[k + 1].x - pts[k].x, pts[k + 1].y - pts[k].y) > 1e-12) {
            last_valid_i = k;
            break;
        }
    }
    const double pad = square_caps ? (half_w * 1.4142135623730951 + 1e-9) : (half_w + 1e-9);
    const double tx0 = target.aabb.x0 - pad;
    const double tx1 = target.aabb.x1 + pad;
    const double ty0 = target.aabb.y0 - pad;
    const double ty1 = target.aabb.y1 + pad;
    bool has_prev = false;
    double prev_ux = 0.0, prev_uy = 0.0;
    for (size_t i = 0; i + 1 < n; ++i) {
        const double x0 = pts[i].x, y0 = pts[i].y;
        const double x1 = pts[i + 1].x, y1 = pts[i + 1].y;
        const double dx = x1 - x0;
        const double dy = y1 - y0;
        const double seg_len = std::hypot(dx, dy);
        if (seg_len <= 1e-12) continue;
        const double inv_l = 1.0 / seg_len;
        const double ux = dx * inv_l;
        const double uy = dy * inv_l;
        if (!((x0 < tx0 && x1 < tx0) || (x0 > tx1 && x1 > tx1) ||
              (y0 < ty0 && y1 < ty0) || (y0 > ty1 && y1 > ty1))) {
            const double ext_start = (square_caps && !has_prev) ? half_w : 0.0;
            const double ext_end = (square_caps && i == last_valid_i) ? half_w : 0.0;
            const double full_len = seg_len + ext_start + ext_end;
            const double shift = 0.5 * (ext_end - ext_start);
            const double mcx = 0.5 * (x0 + x1) + shift * ux;
            const double mcy = 0.5 * (y0 + y1) + shift * uy;
            const OBB seg_obb = OBB::make_dir(mcx, mcy, ux, uy, 2.0 * half_w, full_len);
            if (obb_intersects(seg_obb, target)) return true;
            if (has_prev) {
                const double cr = prev_ux * uy - prev_uy * ux;
                const double dp = prev_ux * ux + prev_uy * uy;
                if (std::abs(cr) > 1e-6 || dp < 0.0) {
                    const JoinWedge w{x0, y0, prev_ux, prev_uy, ux, uy};
                    if (wedge_intersects_obb(w, half_w, target)) return true;
                }
            }
        }
        prev_ux = ux;
        prev_uy = uy;
        has_prev = true;
    }
    if (!has_prev && square_caps) {
        const OBB sq = OBB::make_dir(pts[0].x, pts[0].y, 1.0, 0.0, 2.0 * half_w, 2.0 * half_w);
        return obb_intersects(sq, target);
    }
    return false;
}

inline bool corridor_pts_intersects_poly(
    const std::vector<Vec2>& pts, double half_w, bool square_caps, const Polygon2D& target) noexcept {
    const size_t n = pts.size();
    if (n < 2) return false;
    size_t last_valid_i = n;
    for (size_t k = n - 1; k-- > 0;) {
        if (std::hypot(pts[k + 1].x - pts[k].x, pts[k + 1].y - pts[k].y) > 1e-12) {
            last_valid_i = k;
            break;
        }
    }
    const double pad = square_caps ? (half_w * 1.4142135623730951 + 1e-9) : (half_w + 1e-9);
    const double tx0 = target.aabb.x0 - pad;
    const double tx1 = target.aabb.x1 + pad;
    const double ty0 = target.aabb.y0 - pad;
    const double ty1 = target.aabb.y1 + pad;
    bool has_prev = false;
    double prev_ux = 0.0, prev_uy = 0.0;
    for (size_t i = 0; i + 1 < n; ++i) {
        const double x0 = pts[i].x, y0 = pts[i].y;
        const double x1 = pts[i + 1].x, y1 = pts[i + 1].y;
        const double dx = x1 - x0;
        const double dy = y1 - y0;
        const double seg_len = std::hypot(dx, dy);
        if (seg_len <= 1e-12) continue;
        const double inv_l = 1.0 / seg_len;
        const double ux = dx * inv_l;
        const double uy = dy * inv_l;
        if (!((x0 < tx0 && x1 < tx0) || (x0 > tx1 && x1 > tx1) ||
              (y0 < ty0 && y1 < ty0) || (y0 > ty1 && y1 > ty1))) {
            const double ext_start = (square_caps && !has_prev) ? half_w : 0.0;
            const double ext_end = (square_caps && i == last_valid_i) ? half_w : 0.0;
            const double full_len = seg_len + ext_start + ext_end;
            const double shift = 0.5 * (ext_end - ext_start);
            const double mcx = 0.5 * (x0 + x1) + shift * ux;
            const double mcy = 0.5 * (y0 + y1) + shift * uy;
            const OBB seg_obb = OBB::make_dir(mcx, mcy, ux, uy, 2.0 * half_w, full_len);
            if (target.intersects_obb(seg_obb)) return true;
            if (has_prev) {
                const double cr = prev_ux * uy - prev_uy * ux;
                const double dp = prev_ux * ux + prev_uy * uy;
                if (std::abs(cr) > 1e-6 || dp < 0.0) {
                    const JoinWedge w{x0, y0, prev_ux, prev_uy, ux, uy};
                    if (target.wedge_intersects(w, half_w)) return true;
                }
            }
        }
        prev_ux = ux;
        prev_uy = uy;
        has_prev = true;
    }
    if (!has_prev && square_caps) {
        const OBB sq = OBB::make_dir(pts[0].x, pts[0].y, 1.0, 0.0, 2.0 * half_w, 2.0 * half_w);
        return target.intersects_obb(sq);
    }
    return false;
}

// Analytical EgoExpanded constant-velocity geometry (seconds = 3.0, square cap + round join at P1).
// Exact single OBB when cvy == 0 && cvx >= 0; exact 2-OBB + Disk(P1, hw) + ego_box otherwise.
struct EgoExpandedGeom {
    bool single_obb{true};
    OBB obb0{};      // Straight full OBB, or [P0, P1] with square cap at P0
    OBB obb1{};      // [P1, P2] with square cap at P2 (only if !single_obb)
    Vec2 join_pt{};  // P1
    double join_r{0.0};
    OBB ego_box{};
    AABB aabb{};

    static EgoExpandedGeom build(
        double cx, double cy, double h, double w, double l, double cvx, double cvy, double seconds = 3.0) noexcept {
        EgoExpandedGeom g;
        g.ego_box = OBB::make(cx, cy, h, w, l);
        const double hl = 0.5 * l;
        const double hw = 0.5 * w;
        const double ch = g.ego_box.cos_h;
        const double sh = g.ego_box.sin_h;
        if (cvy == 0.0 && cvx >= 0.0 && w > 0.0 && l > 0.0) {
            g.single_obb = true;
            const double s_max = hl + seconds * cvx;
            const double rect_l = s_max + hl + w;
            const double mid = 0.5 * (s_max - hl);
            g.obb0 = OBB::make(cx + mid * ch, cy + mid * sh, h, w, rect_l);
            g.aabb = g.obb0.aabb;
            return g;
        }
        g.single_obb = false;
        const double fx0 = cx + hl * ch;
        const double fy0 = cy + hl * sh;
        const double rvx = ch * cvx - sh * cvy;
        const double rvy = sh * cvx + ch * cvy;
        const double fx1 = fx0 + seconds * rvx;
        const double fy1 = fy0 + seconds * rvy;
        // Segment 0: [P0, P1] extended by hw at P0
        g.obb0 = OBB::make(cx - 0.5 * hw * ch, cy - 0.5 * hw * sh, h, w, l + hw);
        const double sdx = fx1 - fx0;
        const double sdy = fy1 - fy0;
        const double slen = std::hypot(sdx, sdy);
        if (slen > 1e-12) {
            const double sh2 = std::atan2(sdy, sdx);
            const double ux = sdx / slen;
            const double uy = sdy / slen;
            g.obb1 = OBB::make(0.5 * (fx0 + fx1) + 0.5 * hw * ux, 0.5 * (fy0 + fy1) + 0.5 * hw * uy, sh2, w, slen + hw);
        } else {
            g.obb1 = OBB::make(fx0, fy0, h, w, w);
        }
        g.join_pt = {fx0, fy0};
        g.join_r = hw;
        g.aabb = g.obb0.aabb;
        g.aabb.expand(g.obb1.aabb);
        g.aabb.expand(g.ego_box.aabb);
        g.aabb.expand(fx0 - hw, fy0 - hw);
        g.aabb.expand(fx0 + hw, fy0 + hw);
        return g;
    }

    bool intersects_obb(const OBB& b) const noexcept {
        if (!aabb.overlaps(b.aabb)) return false;
        if (single_obb) return obb_intersects(obb0, b);
        if (obb_intersects(obb0, b)) return true;
        if (obb_intersects(obb1, b)) return true;
        if (disk_intersects_obb(join_pt.x, join_pt.y, join_r, b)) return true;
        return obb_intersects(ego_box, b);
    }

    double distance_to_obb(const OBB& b) const noexcept {
        if (single_obb) return obb_distance(obb0, b);
        double d = obb_distance(obb0, b);
        if (d == 0.0) return 0.0;
        d = std::min(d, obb_distance(obb1, b));
        if (d == 0.0) return 0.0;
        const double d_disk = std::max(0.0, std::sqrt(point_obb_dist_sq(b, join_pt.x, join_pt.y)) - join_r);
        d = std::min(d, d_disk);
        if (d == 0.0) return 0.0;
        return std::min(d, obb_distance(ego_box, b));
    }

    bool intersects_corridor_pts(const std::vector<Vec2>& pts, double half_w) const noexcept {
        const size_t n = pts.size();
        if (n < 2) return false;
        if (single_obb) return corridor_pts_intersects_obb(pts, half_w, false, obb0);
        if (corridor_pts_intersects_obb(pts, half_w, false, obb0)) return true;
        if (corridor_pts_intersects_obb(pts, half_w, false, obb1)) return true;
        if (corridor_pts_intersects_obb(pts, half_w, false, ego_box)) return true;
        const double rsum = join_r + half_w;
        const double rsum2 = rsum * rsum;
        for (size_t i = 0; i + 1 < n; ++i) {
            if (point_seg_dist_sq(join_pt.x, join_pt.y, pts[i].x, pts[i].y, pts[i + 1].x, pts[i + 1].y) <= rsum2) {
                return true;
            }
        }
        return false;
    }
};

// Precomputed flat-capped or square-capped polyline corridor with 16-segment chunk BVH (plus optional union box).
struct FlatCorridor {
    static constexpr uint32_t kChunkSz = 16;
    struct Chunk {
        uint32_t sb{0}, se{0};  // seg_obbs range [sb, se)
        uint32_t jb{0}, je{0};  // join_pts range [jb, je)
        AABB aabb{};
    };

    std::vector<OBB> seg_obbs;
    std::vector<JoinWedge> join_wedges;
    std::vector<Chunk> chunks;
    double half_w{0.0};
    bool has_box{false};
    OBB box{};
    AABB aabb{};

    void clear() noexcept {
        seg_obbs.clear();
        join_wedges.clear();
        chunks.clear();
        half_w = 0.0;
        has_box = false;
        aabb = AABB{};
    }

    void build(const std::vector<Vec2>& pts, double hw, bool square_caps, const OBB* union_box = nullptr) {
        seg_obbs.clear();
        join_wedges.clear();
        chunks.clear();
        half_w = hw;
        aabb = AABB{};
        if (union_box != nullptr) {
            has_box = true;
            box = *union_box;
            aabb.expand(box.aabb);
        } else {
            has_box = false;
        }
        const size_t n = pts.size();
        if (n >= 2) {
            size_t last_valid_end = 0;
            for (size_t k = n - 1; k > 0; --k) {
                if (std::hypot(pts[k].x - pts[k - 1].x, pts[k].y - pts[k - 1].y) > 1e-12) {
                    last_valid_end = k;
                    break;
                }
            }
            seg_obbs.reserve(n - 1);
            Chunk cur{};
            cur.sb = 0; cur.jb = 0;
            uint32_t in_chunk = 0;
            bool has_prev = false;
            double prev_ux = 0.0, prev_uy = 0.0;
            constexpr double kChordTol = 1e-5;  // 0.01 mm exact collinear/near-straight compression
            size_t i = 0;
            while (i + 1 < n) {
                const Vec2 p0 = pts[i];
                size_t j = i + 1;
                double dx = pts[j].x - p0.x;
                double dy = pts[j].y - p0.y;
                double seg_len = std::hypot(dx, dy);
                if (seg_len <= 1e-12) {
                    ++i;
                    continue;
                }
                double inv_l = 1.0 / seg_len;
                double ux = dx * inv_l;
                double uy = dy * inv_l;
                // Greedily merge consecutive vertices only while ALL intermediates stay <= kChordTol of new chord
                while (j + 1 < n) {
                    const double step_x = pts[j + 1].x - pts[j].x;
                    const double step_y = pts[j + 1].y - pts[j].y;
                    if (step_x * ux + step_y * uy <= 0.0) break;  // reversal or zero step
                    const double nx = pts[j + 1].x - p0.x;
                    const double ny = pts[j + 1].y - p0.y;
                    const double perp = std::abs(nx * uy - ny * ux);
                    if (perp > kChordTol) break;
                    const double nlen = std::hypot(nx, ny);
                    if (nlen <= 1e-12) break;
                    const double nux = nx / nlen;
                    const double nuy = ny / nlen;
                    bool all_ok = true;
                    for (size_t m = i + 1; m <= j; ++m) {
                        if (std::abs((pts[m].x - p0.x) * nuy - (pts[m].y - p0.y) * nux) > kChordTol) {
                            all_ok = false;
                            break;
                        }
                    }
                    if (!all_ok) break;
                    ++j;
                    dx = nx;
                    dy = ny;
                    seg_len = nlen;
                    ux = nux;
                    uy = nuy;
                }
                const double ext_start = (square_caps && !has_prev) ? hw : 0.0;
                const double ext_end = (square_caps && j >= last_valid_end) ? hw : 0.0;
                const double full_len = seg_len + ext_start + ext_end;
                const double shift = 0.5 * (ext_end - ext_start);
                const double mcx = 0.5 * (p0.x + pts[j].x) + shift * ux;
                const double mcy = 0.5 * (p0.y + pts[j].y) + shift * uy;
                OBB sobb = OBB::make_dir(mcx, mcy, ux, uy, 2.0 * hw, full_len);
                cur.aabb.expand(sobb.aabb);
                aabb.expand(sobb.aabb);
                seg_obbs.push_back(sobb);
                if (has_prev) {
                    const double cr = prev_ux * uy - prev_uy * ux;
                    const double dp = prev_ux * ux + prev_uy * uy;
                    if (std::abs(cr) > 1e-6 || dp < 0.0) {
                        join_wedges.push_back({p0.x, p0.y, prev_ux, prev_uy, ux, uy});
                        cur.aabb.expand(p0.x - hw, p0.y - hw);
                        cur.aabb.expand(p0.x + hw, p0.y + hw);
                        aabb.expand(p0.x - hw, p0.y - hw);
                        aabb.expand(p0.x + hw, p0.y + hw);
                    }
                }
                prev_ux = ux;
                prev_uy = uy;
                has_prev = true;
                ++in_chunk;
                if (in_chunk == kChunkSz) {
                    cur.se = static_cast<uint32_t>(seg_obbs.size());
                    cur.je = static_cast<uint32_t>(join_wedges.size());
                    chunks.push_back(cur);
                    cur = Chunk{};
                    cur.sb = static_cast<uint32_t>(seg_obbs.size());
                    cur.jb = static_cast<uint32_t>(join_wedges.size());
                    in_chunk = 0;
                }
                i = j;
            }
            if (!has_prev && square_caps) {
                OBB sq = OBB::make_dir(pts[0].x, pts[0].y, 1.0, 0.0, 2.0 * hw, 2.0 * hw);
                cur.aabb.expand(sq.aabb);
                aabb.expand(sq.aabb);
                seg_obbs.push_back(sq);
                ++in_chunk;
            }
            if (in_chunk > 0) {
                cur.se = static_cast<uint32_t>(seg_obbs.size());
                cur.je = static_cast<uint32_t>(join_wedges.size());
                chunks.push_back(cur);
            }
        }
    }

    bool intersects_obb(const OBB& b) const noexcept {
        if (!aabb.overlaps(b.aabb)) return false;
        if (has_box && obb_intersects(box, b)) return true;
        for (const auto& ch : chunks) {
            if (!ch.aabb.overlaps(b.aabb)) continue;
            for (uint32_t i = ch.sb; i < ch.se; ++i) {
                if (obb_intersects(seg_obbs[i], b)) return true;
            }
            for (uint32_t i = ch.jb; i < ch.je; ++i) {
                if (wedge_intersects_obb(join_wedges[i], half_w, b)) return true;
            }
        }
        return false;
    }

    bool intersects_poly(const Polygon2D& p) const noexcept {
        if (!aabb.overlaps(p.aabb)) return false;
        if (has_box && p.intersects_obb(box)) return true;
        for (const auto& ch : chunks) {
            if (!ch.aabb.overlaps(p.aabb)) continue;
            for (uint32_t i = ch.sb; i < ch.se; ++i) {
                if (p.intersects_obb(seg_obbs[i])) return true;
            }
            for (uint32_t i = ch.jb; i < ch.je; ++i) {
                if (p.wedge_intersects(join_wedges[i], half_w)) return true;
            }
        }
        return false;
    }

    bool intersects_corridor(const FlatCorridor& o) const noexcept {
        if (!aabb.overlaps(o.aabb)) return false;
        if (o.has_box && intersects_obb(o.box)) return true;
        if (has_box && o.intersects_obb(box)) return true;
        const double rsum = half_w + o.half_w;
        const double rsum2 = rsum * rsum;
        for (const auto& oc : o.chunks) {
            if (!aabb.overlaps(oc.aabb)) continue;
            for (const auto& ch : chunks) {
                if (!ch.aabb.overlaps(oc.aabb)) continue;
                for (uint32_t oi = oc.sb; oi < oc.se; ++oi) {
                    const auto& os = o.seg_obbs[oi];
                    if (!ch.aabb.overlaps(os.aabb)) continue;
                    for (uint32_t i = ch.sb; i < ch.se; ++i) {
                        if (obb_intersects(seg_obbs[i], os)) return true;
                    }
                    for (uint32_t i = ch.jb; i < ch.je; ++i) {
                        if (wedge_intersects_obb(join_wedges[i], half_w, os)) return true;
                    }
                }
                for (uint32_t oj_i = oc.jb; oj_i < oc.je; ++oj_i) {
                    const auto& ow = o.join_wedges[oj_i];
                    if (ow.cx + o.half_w < ch.aabb.x0 || ow.cx - o.half_w > ch.aabb.x1 ||
                        ow.cy + o.half_w < ch.aabb.y0 || ow.cy - o.half_w > ch.aabb.y1) continue;
                    for (uint32_t i = ch.sb; i < ch.se; ++i) {
                        if (wedge_intersects_obb(ow, o.half_w, seg_obbs[i])) return true;
                    }
                    for (uint32_t i = ch.jb; i < ch.je; ++i) {
                        const auto& w = join_wedges[i];
                        const double dx = ow.cx - w.cx;
                        const double dy = ow.cy - w.cy;
                        if (dx * dx + dy * dy <= rsum2 &&
                            wedge_contains_dir(w, dx, dy) && wedge_contains_dir(ow, -dx, -dy)) {
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }

    bool intersects_ego_exp(const EgoExpandedGeom& e) const noexcept {
        if (!aabb.overlaps(e.aabb)) return false;
        if (e.single_obb) return intersects_obb(e.obb0);
        if (intersects_obb(e.obb0) || intersects_obb(e.obb1) || intersects_obb(e.ego_box)) return true;
        if (has_box && disk_intersects_obb(e.join_pt.x, e.join_pt.y, e.join_r, box)) return true;
        const double rsum = half_w + e.join_r;
        const double rsum2 = rsum * rsum;
        for (const auto& ch : chunks) {
            if (e.join_pt.x + e.join_r < ch.aabb.x0 || e.join_pt.x - e.join_r > ch.aabb.x1 ||
                e.join_pt.y + e.join_r < ch.aabb.y0 || e.join_pt.y - e.join_r > ch.aabb.y1) continue;
            for (uint32_t i = ch.sb; i < ch.se; ++i) {
                if (disk_intersects_obb(e.join_pt.x, e.join_pt.y, e.join_r, seg_obbs[i])) return true;
            }
            for (uint32_t i = ch.jb; i < ch.je; ++i) {
                const auto& w = join_wedges[i];
                const double dx = e.join_pt.x - w.cx;
                const double dy = e.join_pt.y - w.cy;
                if (dx * dx + dy * dy <= rsum2 && wedge_contains_dir(w, dx, dy)) return true;
            }
        }
        return false;
    }

    double distance_to_obb(const OBB& b) const noexcept {
        double best = std::numeric_limits<double>::infinity();
        if (has_box) {
            best = std::min(best, obb_distance(box, b));
            if (best == 0.0) return 0.0;
        }
        for (const auto& ch : chunks) {
            if (ch.aabb.min_dist_sq(b.aabb) >= best * best) continue;
            for (uint32_t i = ch.sb; i < ch.se; ++i) {
                if (seg_obbs[i].aabb.min_dist_sq(b.aabb) >= best * best) continue;
                best = std::min(best, obb_distance(seg_obbs[i], b));
                if (best == 0.0) return 0.0;
            }
            const double lim = best + half_w;
            const double lim2 = lim * lim;
            for (uint32_t i = ch.jb; i < ch.je; ++i) {
                const auto& w = join_wedges[i];
                if (b.aabb.min_dist_sq(w.cx, w.cy) >= lim2) continue;
                const double d = wedge_distance_to_obb(w, half_w, b);
                if (d < best) {
                    best = d;
                    if (best == 0.0) return 0.0;
                }
            }
        }
        return best;
    }

    double distance_to_poly(const Polygon2D& p) const noexcept {
        double best = std::numeric_limits<double>::infinity();
        if (has_box) {
            best = std::min(best, p.distance_to_obb(box));
            if (best == 0.0) return 0.0;
        }
        for (const auto& ch : chunks) {
            if (ch.aabb.min_dist_sq(p.aabb) >= best * best) continue;
            for (uint32_t i = ch.sb; i < ch.se; ++i) {
                if (seg_obbs[i].aabb.min_dist_sq(p.aabb) >= best * best) continue;
                best = std::min(best, p.distance_to_obb_bounded(seg_obbs[i], best * best));
                if (best == 0.0) return 0.0;
            }
            for (uint32_t i = ch.jb; i < ch.je; ++i) {
                best = p.wedge_distance_bounded(join_wedges[i], half_w, best);
                if (best == 0.0) return 0.0;
            }
        }
        return best;
    }

    double distance_to_corridor(const FlatCorridor& o) const noexcept {
        double best = std::numeric_limits<double>::infinity();
        if (o.has_box) {
            best = std::min(best, distance_to_obb(o.box));
            if (best == 0.0) return 0.0;
        }
        if (has_box) {
            best = std::min(best, o.distance_to_obb(box));
            if (best == 0.0) return 0.0;
        }
        const double rsum = half_w + o.half_w;
        for (const auto& oc : o.chunks) {
            if (aabb.min_dist_sq(oc.aabb) >= best * best) continue;
            for (const auto& ch : chunks) {
                if (ch.aabb.min_dist_sq(oc.aabb) >= best * best) continue;
                for (uint32_t oi = oc.sb; oi < oc.se; ++oi) {
                    const auto& os = o.seg_obbs[oi];
                    if (ch.aabb.min_dist_sq(os.aabb) >= best * best) continue;
                    for (uint32_t i = ch.sb; i < ch.se; ++i) {
                        if (seg_obbs[i].aabb.min_dist_sq(os.aabb) >= best * best) continue;
                        best = std::min(best, obb_distance(seg_obbs[i], os));
                        if (best == 0.0) return 0.0;
                    }
                    const double lim = best + half_w;
                    const double lim2 = lim * lim;
                    for (uint32_t i = ch.jb; i < ch.je; ++i) {
                        const auto& w = join_wedges[i];
                        if (os.aabb.min_dist_sq(w.cx, w.cy) >= lim2) continue;
                        const double d = wedge_distance_to_obb(w, half_w, os);
                        if (d < best) { best = d; if (best == 0.0) return 0.0; }
                    }
                }
                for (uint32_t oj_i = oc.jb; oj_i < oc.je; ++oj_i) {
                    const auto& ow = o.join_wedges[oj_i];
                    const double lim_o = best + o.half_w;
                    if (ch.aabb.min_dist_sq(ow.cx, ow.cy) >= lim_o * lim_o) continue;
                    const double lim_o2 = lim_o * lim_o;
                    for (uint32_t i = ch.sb; i < ch.se; ++i) {
                        if (seg_obbs[i].aabb.min_dist_sq(ow.cx, ow.cy) >= lim_o2) continue;
                        const double d = wedge_distance_to_obb(ow, o.half_w, seg_obbs[i]);
                        if (d < best) { best = d; if (best == 0.0) return 0.0; }
                    }
                    const double lim_jj = best + rsum;
                    const double lim_jj2 = lim_jj * lim_jj;
                    for (uint32_t i = ch.jb; i < ch.je; ++i) {
                        const auto& w = join_wedges[i];
                        const double dx = ow.cx - w.cx;
                        const double dy = ow.cy - w.cy;
                        const double d2 = dx * dx + dy * dy;
                        if (d2 >= lim_jj2) continue;
                        if (!wedge_contains_dir(w, dx, dy) || !wedge_contains_dir(ow, -dx, -dy)) continue;
                        const double d = std::max(0.0, std::sqrt(d2) - rsum);
                        if (d < best) { best = d; if (best == 0.0) return 0.0; }
                    }
                }
            }
        }
        return best;
    }

    double distance_to_ego_exp(const EgoExpandedGeom& e) const noexcept {
        if (e.single_obb) return distance_to_obb(e.obb0);
        double best = distance_to_obb(e.obb0);
        if (best == 0.0) return 0.0;
        best = std::min(best, distance_to_obb(e.obb1));
        if (best == 0.0) return 0.0;
        best = std::min(best, distance_to_obb(e.ego_box));
        if (best == 0.0) return 0.0;
        if (has_box) {
            best = std::min(best, std::max(0.0, std::sqrt(point_obb_dist_sq(box, e.join_pt.x, e.join_pt.y)) - e.join_r));
            if (best == 0.0) return 0.0;
        }
        const double rsum = half_w + e.join_r;
        for (const auto& ch : chunks) {
            const double lim = best + e.join_r;
            if (ch.aabb.min_dist_sq(e.join_pt.x, e.join_pt.y) >= lim * lim) continue;
            for (uint32_t i = ch.sb; i < ch.se; ++i) {
                const double d = std::max(0.0, std::sqrt(point_obb_dist_sq(seg_obbs[i], e.join_pt.x, e.join_pt.y)) - e.join_r);
                if (d < best) { best = d; if (best == 0.0) return 0.0; }
            }
            for (uint32_t i = ch.jb; i < ch.je; ++i) {
                const auto& w = join_wedges[i];
                const double dx = e.join_pt.x - w.cx;
                const double dy = e.join_pt.y - w.cy;
                if (!wedge_contains_dir(w, dx, dy)) continue;
                const double d = std::max(0.0, std::hypot(dx, dy) - rsum);
                if (d < best) { best = d; if (best == 0.0) return 0.0; }
            }
        }
        return best;
    }
};

// Interpolate (x, y) on a sorted (pts, prog) polyline matching InterpPath::interpolate_xy.
inline Vec2 interp_xy_sorted(const std::vector<Vec2>& pts, const std::vector<double>& prog, double s) noexcept {
    const size_t n = pts.size();
    if (n == 0) return {0.0, 0.0};
    if (n == 1 || s <= prog.front()) return pts.front();
    if (s >= prog.back()) return pts.back();
    auto it = std::upper_bound(prog.begin(), prog.end(), s);
    size_t i = (it == prog.begin()) ? 0 : static_cast<size_t>((it - prog.begin()) - 1);
    if (i + 1 >= n) i = n - 2;
    const double seg = prog[i + 1] - prog[i];
    const double t = (seg > 0.0) ? std::clamp((s - prog[i]) / seg, 0.0, 1.0) : 0.0;
    return {pts[i].x + t * (pts[i + 1].x - pts[i].x), pts[i].y + t * (pts[i + 1].y - pts[i].y)};
}

// Progress-indexed compressed polyline corridor built ONCE per immutable InterpPath.
// Supports O(log M) zero-alloc suffix views [bp, end_p] (for IDM agents) and exact
// slice queries [start_p, end_p] (for IDM agent footprints and MOBIL 16-step rollouts).
struct IndexedPathCorridor {
    static constexpr uint32_t kChunkSz = 16;
    struct Chunk {
        uint32_t sb{0}, se{0};
        AABB aabb{};
    };

    std::vector<OBB> seg_obbs;          // M flat-capped compressed chord OBBs
    std::vector<double> seg_p0;         // start progress of each chord
    std::vector<double> seg_p1;         // end progress of each chord
    std::vector<Vec2> seg_pt0;          // start point of each chord
    std::vector<Vec2> seg_pt1;          // end point of each chord
    std::vector<int32_t> seg_wedge;     // index in join_wedges of join BEFORE seg m, or -1
    std::vector<JoinWedge> join_wedges;
    std::vector<Chunk> chunks;
    std::vector<AABB> suffix_aabb;      // suffix_aabb[m] = union of seg_obbs[m..M-1] & their joins
    double half_w{0.0};

    bool empty() const noexcept { return seg_obbs.empty(); }

    void build(const std::vector<Vec2>& pts, const std::vector<double>& prog, double hw) {
        seg_obbs.clear();
        seg_p0.clear();
        seg_p1.clear();
        seg_pt0.clear();
        seg_pt1.clear();
        seg_wedge.clear();
        join_wedges.clear();
        chunks.clear();
        suffix_aabb.clear();
        half_w = hw;

        const size_t n = pts.size();
        if (n < 2 || prog.size() != n) return;
        constexpr double kChordTol = 1e-5;
        bool has_prev = false;
        double prev_ux = 0.0, prev_uy = 0.0;
        size_t i = 0;
        while (i + 1 < n) {
            const Vec2 p0 = pts[i];
            size_t j = i + 1;
            double dx = pts[j].x - p0.x;
            double dy = pts[j].y - p0.y;
            double seg_len = std::hypot(dx, dy);
            if (seg_len <= 1e-12) {
                ++i;
                continue;
            }
            double inv_l = 1.0 / seg_len;
            double ux = dx * inv_l;
            double uy = dy * inv_l;
            while (j + 1 < n) {
                const double step_x = pts[j + 1].x - pts[j].x;
                const double step_y = pts[j + 1].y - pts[j].y;
                if (step_x * ux + step_y * uy <= 0.0) break;
                const double nx = pts[j + 1].x - p0.x;
                const double ny = pts[j + 1].y - p0.y;
                if (std::abs(nx * uy - ny * ux) > kChordTol) break;
                const double nlen = std::hypot(nx, ny);
                if (nlen <= 1e-12) break;
                const double nux = nx / nlen;
                const double nuy = ny / nlen;
                bool all_ok = true;
                for (size_t m = i + 1; m <= j; ++m) {
                    if (std::abs((pts[m].x - p0.x) * nuy - (pts[m].y - p0.y) * nux) > kChordTol) {
                        all_ok = false;
                        break;
                    }
                }
                if (!all_ok) break;
                ++j;
                dx = nx;
                dy = ny;
                seg_len = nlen;
                ux = nux;
                uy = nuy;
            }
            OBB sobb = OBB::make_dir(0.5 * (p0.x + pts[j].x), 0.5 * (p0.y + pts[j].y), ux, uy, 2.0 * hw, seg_len);
            int32_t widx = -1;
            if (has_prev) {
                const double cr = prev_ux * uy - prev_uy * ux;
                const double dp = prev_ux * ux + prev_uy * uy;
                if (std::abs(cr) > 1e-6 || dp < 0.0) {
                    widx = static_cast<int32_t>(join_wedges.size());
                    join_wedges.push_back({p0.x, p0.y, prev_ux, prev_uy, ux, uy});
                }
            }
            seg_obbs.push_back(sobb);
            seg_p0.push_back(prog[i]);
            seg_p1.push_back(prog[j]);
            seg_pt0.push_back(p0);
            seg_pt1.push_back(pts[j]);
            seg_wedge.push_back(widx);
            prev_ux = ux;
            prev_uy = uy;
            has_prev = true;
            i = j;
        }

        const size_t M = seg_obbs.size();
        if (M == 0) return;

        // Build 16-segment chunk BVH (each chunk AABB covers its segments and their preceding wedges)
        chunks.reserve((M + kChunkSz - 1) / kChunkSz);
        for (uint32_t sb = 0; sb < static_cast<uint32_t>(M); sb += kChunkSz) {
            const uint32_t se = std::min<uint32_t>(sb + kChunkSz, static_cast<uint32_t>(M));
            Chunk ch{sb, se, AABB{}};
            for (uint32_t k = sb; k < se; ++k) {
                ch.aabb.expand(seg_obbs[k].aabb);
                if (seg_wedge[k] >= 0) {
                    const auto& w = join_wedges[static_cast<size_t>(seg_wedge[k])];
                    ch.aabb.expand(w.cx - hw, w.cy - hw);
                    ch.aabb.expand(w.cx + hw, w.cy + hw);
                }
            }
            chunks.push_back(ch);
        }

        // Reverse cumulative AABB for O(1) suffix AABB computation
        suffix_aabb.resize(M);
        AABB acc{};
        for (size_t k = M; k-- > 0;) {
            acc.expand(seg_obbs[k].aabb);
            if (k + 1 < M && seg_wedge[k + 1] >= 0) {
                const auto& w = join_wedges[static_cast<size_t>(seg_wedge[k + 1])];
                acc.expand(w.cx - hw, w.cy - hw);
                acc.expand(w.cx + hw, w.cy + hw);
            }
            suffix_aabb[k] = acc;
        }
    }

    // Zero-allocation flat-capped suffix view over [bp, end_p] for IDM agents.
    struct SuffixView {
        const IndexedPathCorridor* base{nullptr};
        bool has_prefix{false};
        OBB prefix_obb{};
        bool has_first_wedge{false};
        JoinWedge first_wedge{};
        uint32_t suf_seg{0};
        double half_w{0.0};
        AABB aabb{};

        bool intersects_obb(const OBB& b) const noexcept {
            if (!aabb.overlaps(b.aabb)) return false;
            if (has_prefix && obb_intersects(prefix_obb, b)) return true;
            if (has_first_wedge && wedge_intersects_obb(first_wedge, half_w, b)) return true;
            if (!base || suf_seg >= base->seg_obbs.size()) return false;
            const uint32_t c0 = suf_seg / kChunkSz;
            for (uint32_t ci = c0; ci < static_cast<uint32_t>(base->chunks.size()); ++ci) {
                const auto& ch = base->chunks[ci];
                if (!ch.aabb.overlaps(b.aabb)) continue;
                const uint32_t lo = std::max(ch.sb, suf_seg);
                for (uint32_t i = lo; i < ch.se; ++i) {
                    if (obb_intersects(base->seg_obbs[i], b)) return true;
                    if (i > suf_seg && base->seg_wedge[i] >= 0) {
                        if (wedge_intersects_obb(base->join_wedges[static_cast<size_t>(base->seg_wedge[i])], half_w, b)) {
                            return true;
                        }
                    }
                }
            }
            return false;
        }

        bool intersects_poly(const Polygon2D& p) const noexcept {
            if (!aabb.overlaps(p.aabb)) return false;
            if (has_prefix && p.intersects_obb(prefix_obb)) return true;
            if (has_first_wedge && p.wedge_intersects(first_wedge, half_w)) return true;
            if (!base || suf_seg >= base->seg_obbs.size()) return false;
            const uint32_t c0 = suf_seg / kChunkSz;
            for (uint32_t ci = c0; ci < static_cast<uint32_t>(base->chunks.size()); ++ci) {
                const auto& ch = base->chunks[ci];
                if (!ch.aabb.overlaps(p.aabb)) continue;
                const uint32_t lo = std::max(ch.sb, suf_seg);
                for (uint32_t i = lo; i < ch.se; ++i) {
                    if (p.intersects_obb(base->seg_obbs[i])) return true;
                    if (i > suf_seg && base->seg_wedge[i] >= 0) {
                        if (p.wedge_intersects(base->join_wedges[static_cast<size_t>(base->seg_wedge[i])], half_w)) {
                            return true;
                        }
                    }
                }
            }
            return false;
        }

        bool intersects_corridor(const FlatCorridor& o) const noexcept {
            if (!aabb.overlaps(o.aabb)) return false;
            if (o.has_box && intersects_obb(o.box)) return true;
            const double rsum = half_w + o.half_w;
            const double rsum2 = rsum * rsum;
            auto check_prefix_vs_o = [&]() noexcept -> bool {
                if (has_prefix && o.intersects_obb(prefix_obb)) return true;
                if (has_first_wedge) {
                    for (const auto& oc : o.chunks) {
                        if (first_wedge.cx + half_w < oc.aabb.x0 || first_wedge.cx - half_w > oc.aabb.x1 ||
                            first_wedge.cy + half_w < oc.aabb.y0 || first_wedge.cy - half_w > oc.aabb.y1) continue;
                        for (uint32_t oi = oc.sb; oi < oc.se; ++oi) {
                            if (wedge_intersects_obb(first_wedge, half_w, o.seg_obbs[oi])) return true;
                        }
                        for (uint32_t oj_i = oc.jb; oj_i < oc.je; ++oj_i) {
                            const auto& ow = o.join_wedges[oj_i];
                            const double dx = ow.cx - first_wedge.cx;
                            const double dy = ow.cy - first_wedge.cy;
                            if (dx * dx + dy * dy <= rsum2 &&
                                wedge_contains_dir(first_wedge, dx, dy) && wedge_contains_dir(ow, -dx, -dy)) {
                                return true;
                            }
                        }
                    }
                }
                return false;
            };
            if (check_prefix_vs_o()) return true;
            if (!base || suf_seg >= base->seg_obbs.size()) return false;
            const uint32_t c0 = suf_seg / kChunkSz;
            for (const auto& oc : o.chunks) {
                if (!aabb.overlaps(oc.aabb)) continue;
                for (uint32_t ci = c0; ci < static_cast<uint32_t>(base->chunks.size()); ++ci) {
                    const auto& ch = base->chunks[ci];
                    if (!ch.aabb.overlaps(oc.aabb)) continue;
                    const uint32_t lo = std::max(ch.sb, suf_seg);
                    for (uint32_t oi = oc.sb; oi < oc.se; ++oi) {
                        const auto& os = o.seg_obbs[oi];
                        if (!ch.aabb.overlaps(os.aabb)) continue;
                        for (uint32_t i = lo; i < ch.se; ++i) {
                            if (obb_intersects(base->seg_obbs[i], os)) return true;
                            if (i > suf_seg && base->seg_wedge[i] >= 0) {
                                if (wedge_intersects_obb(base->join_wedges[static_cast<size_t>(base->seg_wedge[i])], half_w, os)) {
                                    return true;
                                }
                            }
                        }
                    }
                    for (uint32_t oj_i = oc.jb; oj_i < oc.je; ++oj_i) {
                        const auto& ow = o.join_wedges[oj_i];
                        if (ow.cx + o.half_w < ch.aabb.x0 || ow.cx - o.half_w > ch.aabb.x1 ||
                            ow.cy + o.half_w < ch.aabb.y0 || ow.cy - o.half_w > ch.aabb.y1) continue;
                        for (uint32_t i = lo; i < ch.se; ++i) {
                            if (wedge_intersects_obb(ow, o.half_w, base->seg_obbs[i])) return true;
                            if (i > suf_seg && base->seg_wedge[i] >= 0) {
                                const auto& w = base->join_wedges[static_cast<size_t>(base->seg_wedge[i])];
                                const double dx = ow.cx - w.cx;
                                const double dy = ow.cy - w.cy;
                                if (dx * dx + dy * dy <= rsum2 &&
                                    wedge_contains_dir(w, dx, dy) && wedge_contains_dir(ow, -dx, -dy)) {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
            return false;
        }

        bool intersects_ego_exp(const EgoExpandedGeom& e) const noexcept {
            if (!aabb.overlaps(e.aabb)) return false;
            if (e.single_obb) return intersects_obb(e.obb0);
            if (intersects_obb(e.obb0) || intersects_obb(e.obb1) || intersects_obb(e.ego_box)) return true;
            const double rsum = half_w + e.join_r;
            const double rsum2 = rsum * rsum;
            if (has_prefix && disk_intersects_obb(e.join_pt.x, e.join_pt.y, e.join_r, prefix_obb)) return true;
            if (has_first_wedge) {
                const double dx = e.join_pt.x - first_wedge.cx;
                const double dy = e.join_pt.y - first_wedge.cy;
                if (dx * dx + dy * dy <= rsum2 && wedge_contains_dir(first_wedge, dx, dy)) return true;
            }
            if (!base || suf_seg >= base->seg_obbs.size()) return false;
            const uint32_t c0 = suf_seg / kChunkSz;
            for (uint32_t ci = c0; ci < static_cast<uint32_t>(base->chunks.size()); ++ci) {
                const auto& ch = base->chunks[ci];
                if (e.join_pt.x + e.join_r < ch.aabb.x0 || e.join_pt.x - e.join_r > ch.aabb.x1 ||
                    e.join_pt.y + e.join_r < ch.aabb.y0 || e.join_pt.y - e.join_r > ch.aabb.y1) continue;
                const uint32_t lo = std::max(ch.sb, suf_seg);
                for (uint32_t i = lo; i < ch.se; ++i) {
                    if (disk_intersects_obb(e.join_pt.x, e.join_pt.y, e.join_r, base->seg_obbs[i])) return true;
                    if (i > suf_seg && base->seg_wedge[i] >= 0) {
                        const auto& w = base->join_wedges[static_cast<size_t>(base->seg_wedge[i])];
                        const double dx = e.join_pt.x - w.cx;
                        const double dy = e.join_pt.y - w.cy;
                        if (dx * dx + dy * dy <= rsum2 && wedge_contains_dir(w, dx, dy)) return true;
                    }
                }
            }
            return false;
        }
    };

    SuffixView make_suffix_view(
        double bp, const std::vector<Vec2>& pts, const std::vector<double>& prog) const noexcept {
        SuffixView v{};
        v.base = this;
        v.half_w = half_w;
        const size_t M = seg_obbs.size();
        if (M == 0 || pts.size() < 2) {
            v.suf_seg = static_cast<uint32_t>(M);
            return v;
        }
        bp = std::clamp(bp, prog.front(), prog.back());
        auto it = std::upper_bound(seg_p1.begin(), seg_p1.end(), bp);
        if (it == seg_p1.end()) {
            // Exact trim_path tail rule: when bp >= end_p, use last segment [pts[n-2], pts[n-1]]
            const size_t n = pts.size();
            const double dx = pts[n - 1].x - pts[n - 2].x;
            const double dy = pts[n - 1].y - pts[n - 2].y;
            const double sl = std::hypot(dx, dy);
            if (sl > 1e-12) {
                v.has_prefix = true;
                v.prefix_obb = OBB::make_dir(
                    0.5 * (pts[n - 2].x + pts[n - 1].x), 0.5 * (pts[n - 2].y + pts[n - 1].y),
                    dx / sl, dy / sl, 2.0 * half_w, sl);
                v.aabb = v.prefix_obb.aabb;
            }
            v.suf_seg = static_cast<uint32_t>(M);
            return v;
        }
        const size_t m0 = static_cast<size_t>(it - seg_p1.begin());
        if (bp <= seg_p0[m0]) {
            v.suf_seg = static_cast<uint32_t>(m0);
            v.aabb = suffix_aabb[m0];
            return v;
        }
        const Vec2 ps = interp_xy_sorted(pts, prog, bp);
        const Vec2 pe = seg_pt1[m0];
        const double dx = pe.x - ps.x;
        const double dy = pe.y - ps.y;
        const double sl = std::hypot(dx, dy);
        v.suf_seg = static_cast<uint32_t>(m0 + 1);
        if (sl > 1e-12) {
            const double ux = dx / sl;
            const double uy = dy / sl;
            v.has_prefix = true;
            v.prefix_obb = OBB::make_dir(0.5 * (ps.x + pe.x), 0.5 * (ps.y + pe.y), ux, uy, 2.0 * half_w, sl);
            v.aabb = v.prefix_obb.aabb;
            if (v.suf_seg < M) {
                const auto& next_s = seg_obbs[v.suf_seg];
                const double cr = ux * next_s.sin_h - uy * next_s.cos_h;
                const double dp = ux * next_s.cos_h + uy * next_s.sin_h;
                if (std::abs(cr) > 1e-6 || dp < 0.0) {
                    v.has_first_wedge = true;
                    v.first_wedge = {pe.x, pe.y, ux, uy, next_s.cos_h, next_s.sin_h};
                    v.aabb.expand(pe.x - half_w, pe.y - half_w);
                    v.aabb.expand(pe.x + half_w, pe.y + half_w);
                }
            }
        }
        if (v.suf_seg < M) v.aabb.expand(suffix_aabb[v.suf_seg]);
        return v;
    }

    // Build a FlatCorridor for a short flat-capped slice [sp, ep] + union_box directly from precomputed chords!
    void build_flat_slice_into(
        double sp, double ep, const std::vector<Vec2>& pts, const std::vector<double>& prog,
        const OBB* union_box, FlatCorridor& out) const {
        out.seg_obbs.clear();
        out.join_wedges.clear();
        out.chunks.clear();
        out.half_w = half_w;
        out.aabb = AABB{};
        if (union_box != nullptr) {
            out.has_box = true;
            out.box = *union_box;
            out.aabb.expand(out.box.aabb);
        } else {
            out.has_box = false;
        }
        const size_t M = seg_obbs.size();
        const size_t n = pts.size();
        if (M == 0 || n < 2) return;
        const double lo = prog.front();
        const double hi = prog.back();
        sp = std::clamp(sp, lo, hi);
        ep = std::clamp(ep, lo, hi);

        auto emit_seg_and_join = [&](const OBB& sobb, Vec2 p0, bool& has_prev, double& pux, double& puy,
                                     FlatCorridor::Chunk& cur, uint32_t& in_ch) {
            out.seg_obbs.push_back(sobb);
            cur.aabb.expand(sobb.aabb);
            out.aabb.expand(sobb.aabb);
            if (has_prev) {
                const double cr = pux * sobb.sin_h - puy * sobb.cos_h;
                const double dp = pux * sobb.cos_h + puy * sobb.sin_h;
                if (std::abs(cr) > 1e-6 || dp < 0.0) {
                    out.join_wedges.push_back({p0.x, p0.y, pux, puy, sobb.cos_h, sobb.sin_h});
                    cur.aabb.expand(p0.x - half_w, p0.y - half_w);
                    cur.aabb.expand(p0.x + half_w, p0.y + half_w);
                    out.aabb.expand(p0.x - half_w, p0.y - half_w);
                    out.aabb.expand(p0.x + half_w, p0.y + half_w);
                }
            }
            pux = sobb.cos_h;
            puy = sobb.sin_h;
            has_prev = true;
            ++in_ch;
            if (in_ch == FlatCorridor::kChunkSz) {
                cur.se = static_cast<uint32_t>(out.seg_obbs.size());
                cur.je = static_cast<uint32_t>(out.join_wedges.size());
                out.chunks.push_back(cur);
                cur = FlatCorridor::Chunk{};
                cur.sb = static_cast<uint32_t>(out.seg_obbs.size());
                cur.jb = static_cast<uint32_t>(out.join_wedges.size());
                in_ch = 0;
            }
        };

        auto emit_pts_obb = [&](Vec2 a, Vec2 b, bool& has_prev, double& pux, double& puy,
                                FlatCorridor::Chunk& cur, uint32_t& in_ch) {
            const double dx = b.x - a.x, dy = b.y - a.y;
            const double sl = std::hypot(dx, dy);
            if (sl <= 1e-12) return;
            OBB sobb = OBB::make_dir(0.5 * (a.x + b.x), 0.5 * (a.y + b.y), dx / sl, dy / sl, 2.0 * half_w, sl);
            emit_seg_and_join(sobb, a, has_prev, pux, puy, cur, in_ch);
        };

        FlatCorridor::Chunk cur{};
        uint32_t in_ch = 0;
        bool has_prev = false;
        double pux = 0.0, puy = 0.0;

        auto it0 = std::upper_bound(seg_p1.begin(), seg_p1.end(), sp);
        if (it0 == seg_p1.end()) {
            emit_pts_obb(pts[n - 2], pts[n - 1], has_prev, pux, puy, cur, in_ch);
        } else if (ep <= lo) {
            emit_pts_obb(pts[0], pts[1], has_prev, pux, puy, cur, in_ch);
        } else {
            const size_t m0 = static_cast<size_t>(it0 - seg_p1.begin());
            auto it1 = std::lower_bound(seg_p0.begin(), seg_p0.end(), ep);
            size_t m1 = (it1 == seg_p0.begin()) ? 0 : static_cast<size_t>((it1 - seg_p0.begin()) - 1);
            if (m1 < m0) m1 = m0;
            const Vec2 ps = interp_xy_sorted(pts, prog, sp);
            const Vec2 pe = interp_xy_sorted(pts, prog, ep);
            if (m0 == m1) {
                emit_pts_obb(ps, pe, has_prev, pux, puy, cur, in_ch);
            } else {
                emit_pts_obb(ps, seg_pt1[m0], has_prev, pux, puy, cur, in_ch);
                for (size_t k = m0 + 1; k < m1; ++k) {
                    emit_seg_and_join(seg_obbs[k], seg_pt0[k], has_prev, pux, puy, cur, in_ch);
                }
                emit_pts_obb(seg_pt0[m1], pe, has_prev, pux, puy, cur, in_ch);
            }
        }
        if (in_ch > 0) {
            cur.se = static_cast<uint32_t>(out.seg_obbs.size());
            cur.je = static_cast<uint32_t>(out.join_wedges.size());
            out.chunks.push_back(cur);
        }
    }

    // Exact square-capped slice view [start_p, end_p] for MOBIL planner query_leading_object!
    struct SquareSliceView {
        const IndexedPathCorridor* base{nullptr};
        bool single_seg{false};
        bool has_start{false};
        bool has_end{false};
        bool has_start_w{false};
        bool has_end_w{false};
        OBB start_obb{};
        OBB end_obb{};
        JoinWedge start_w{};
        JoinWedge end_w{};
        uint32_t mid_b{0};  // interior precomputed segments [mid_b, mid_e)
        uint32_t mid_e{0};
        double half_w{0.0};
        AABB aabb{};

        bool intersects_obb(const OBB& target) const noexcept {
            if (!aabb.overlaps(target.aabb)) return false;
            if (has_start && obb_intersects(start_obb, target)) return true;
            if (has_start_w && wedge_intersects_obb(start_w, half_w, target)) return true;
            if (has_end && obb_intersects(end_obb, target)) return true;
            if (has_end_w && wedge_intersects_obb(end_w, half_w, target)) return true;
            if (!base || mid_b >= mid_e) return false;
            const uint32_t c0 = mid_b / kChunkSz;
            const uint32_t c1 = (mid_e - 1) / kChunkSz;
            for (uint32_t ci = c0; ci <= c1; ++ci) {
                const auto& ch = base->chunks[ci];
                if (!ch.aabb.overlaps(target.aabb)) continue;
                const uint32_t lo = std::max(ch.sb, mid_b);
                const uint32_t hi = std::min(ch.se, mid_e);
                for (uint32_t i = lo; i < hi; ++i) {
                    if (obb_intersects(base->seg_obbs[i], target)) return true;
                    if (i > mid_b && base->seg_wedge[i] >= 0) {
                        if (wedge_intersects_obb(base->join_wedges[static_cast<size_t>(base->seg_wedge[i])], half_w, target)) {
                            return true;
                        }
                    }
                }
            }
            return false;
        }
    };

    SquareSliceView make_square_slice_view(
        double start_p, double end_p, const std::vector<Vec2>& pts, const std::vector<double>& prog) const noexcept {
        SquareSliceView sv{};
        sv.base = this;
        sv.half_w = half_w;
        const size_t M = seg_obbs.size();
        const size_t n = pts.size();
        if (M == 0 || n < 2) return sv;
        const double lo = prog.front();
        const double hi = prog.back();
        start_p = std::clamp(start_p, lo, hi);
        end_p = std::clamp(end_p, lo, hi);
        if (end_p < start_p) end_p = start_p;

        auto make_cap_obb = [&](Vec2 a, Vec2 b, bool cap_s, bool cap_e, bool& ok_out) noexcept -> OBB {
            const double dx = b.x - a.x, dy = b.y - a.y;
            const double sl = std::hypot(dx, dy);
            if (sl <= 1e-12) { ok_out = false; return OBB{}; }
            ok_out = true;
            const double ux = dx / sl, uy = dy / sl;
            const double es = cap_s ? half_w : 0.0;
            const double ee = cap_e ? half_w : 0.0;
            const double sh = 0.5 * (ee - es);
            return OBB::make_dir(0.5 * (a.x + b.x) + sh * ux, 0.5 * (a.y + b.y) + sh * uy, ux, uy, 2.0 * half_w, sl + es + ee);
        };

        const Vec2 ps = interp_xy_sorted(pts, prog, start_p);
        if (end_p <= lo || start_p >= hi || (end_p - start_p) <= 1e-12) {
            sv.single_seg = true;
            sv.has_start = true;
            sv.start_obb = OBB::make_dir(ps.x, ps.y, 1.0, 0.0, 2.0 * half_w, 2.0 * half_w);
            sv.aabb = sv.start_obb.aabb;
            return sv;
        }
        auto it0 = std::upper_bound(seg_p1.begin(), seg_p1.end(), start_p);
        if (it0 == seg_p1.end()) {
            sv.single_seg = true;
            sv.has_start = true;
            sv.start_obb = OBB::make_dir(ps.x, ps.y, 1.0, 0.0, 2.0 * half_w, 2.0 * half_w);
            sv.aabb = sv.start_obb.aabb;
            return sv;
        }
        const size_t m0 = static_cast<size_t>(it0 - seg_p1.begin());
        auto it1 = std::lower_bound(seg_p0.begin(), seg_p0.end(), end_p);
        size_t m1 = (it1 == seg_p0.begin()) ? 0 : static_cast<size_t>((it1 - seg_p0.begin()) - 1);
        if (m1 < m0) m1 = m0;

        const Vec2 pe = interp_xy_sorted(pts, prog, end_p);
        if (m0 == m1) {
            sv.single_seg = true;
            sv.start_obb = make_cap_obb(ps, pe, true, true, sv.has_start);
            if (!sv.has_start) {
                sv.has_start = true;
                sv.start_obb = OBB::make_dir(ps.x, ps.y, 1.0, 0.0, 2.0 * half_w, 2.0 * half_w);
            }
            sv.aabb = sv.start_obb.aabb;
            return sv;
        }

        // Start segment [ps, seg_pt1[m0]] with square cap at start_p
        Vec2 sa = ps, sb = seg_pt1[m0];
        Vec2 ea = seg_pt0[m1], eb = pe;
        sv.start_obb = make_cap_obb(sa, sb, true, false, sv.has_start);
        // End segment [seg_pt0[m1], pe] with square cap at end_p
        sv.end_obb = make_cap_obb(ea, eb, false, true, sv.has_end);
        sv.mid_b = static_cast<uint32_t>(m0 + 1);
        sv.mid_e = static_cast<uint32_t>(m1);

        // Handle rare degenerate start or end segment (zero length when ps==seg_pt1[m0] or pe==seg_pt0[m1])
        if (!sv.has_start && sv.mid_b < sv.mid_e) {
            const uint32_t k = sv.mid_b++;
            sa = seg_pt0[k];
            sb = seg_pt1[k];
            sv.start_obb = make_cap_obb(sa, sb, true, false, sv.has_start);
        }
        if (!sv.has_end && sv.mid_b < sv.mid_e) {
            const uint32_t k = --sv.mid_e;
            ea = seg_pt0[k];
            eb = seg_pt1[k];
            sv.end_obb = make_cap_obb(ea, eb, false, true, sv.has_end);
        }
        if (!sv.has_start && sv.has_end) {
            // Re-cap the actual end segment on both ends
            sv.end_obb = make_cap_obb(ea, eb, true, true, sv.has_end);
        } else if (sv.has_start && !sv.has_end) {
            // Re-cap the actual start segment (including promoted mid segment!) on both ends
            sv.start_obb = make_cap_obb(sa, sb, true, true, sv.has_start);
        } else if (!sv.has_start && !sv.has_end && sv.mid_b == sv.mid_e) {
            sv.has_start = true;
            sv.start_obb = OBB::make_dir(ps.x, ps.y, 1.0, 0.0, 2.0 * half_w, 2.0 * half_w);
        }

        if (sv.has_start) sv.aabb.expand(sv.start_obb.aabb);
        if (sv.has_end) sv.aabb.expand(sv.end_obb.aabb);

        // Join wedges connecting start_obb -> mid (or end_obb) and mid -> end_obb
        if (sv.has_start) {
            const Vec2 jp = (sv.mid_b < sv.mid_e) ? seg_pt0[sv.mid_b] : ea;
            const double nx = (sv.mid_b < sv.mid_e) ? seg_obbs[sv.mid_b].cos_h : (sv.has_end ? sv.end_obb.cos_h : sv.start_obb.cos_h);
            const double ny = (sv.mid_b < sv.mid_e) ? seg_obbs[sv.mid_b].sin_h : (sv.has_end ? sv.end_obb.sin_h : sv.start_obb.sin_h);
            if (sv.mid_b < sv.mid_e || sv.has_end) {
                const double cr = sv.start_obb.cos_h * ny - sv.start_obb.sin_h * nx;
                const double dp = sv.start_obb.cos_h * nx + sv.start_obb.sin_h * ny;
                if (std::abs(cr) > 1e-6 || dp < 0.0) {
                    sv.has_start_w = true;
                    sv.start_w = {jp.x, jp.y, sv.start_obb.cos_h, sv.start_obb.sin_h, nx, ny};
                    sv.aabb.expand(jp.x - half_w, jp.y - half_w);
                    sv.aabb.expand(jp.x + half_w, jp.y + half_w);
                }
            }
        }
        if (sv.has_end && sv.mid_b < sv.mid_e) {
            const uint32_t last_mid = sv.mid_e - 1;
            const Vec2 jp = seg_pt1[last_mid];
            const double px = seg_obbs[last_mid].cos_h, py = seg_obbs[last_mid].sin_h;
            const double cr = px * sv.end_obb.sin_h - py * sv.end_obb.cos_h;
            const double dp = px * sv.end_obb.cos_h + py * sv.end_obb.sin_h;
            if (std::abs(cr) > 1e-6 || dp < 0.0) {
                sv.has_end_w = true;
                sv.end_w = {jp.x, jp.y, px, py, sv.end_obb.cos_h, sv.end_obb.sin_h};
                sv.aabb.expand(jp.x - half_w, jp.y - half_w);
                sv.aabb.expand(jp.x + half_w, jp.y + half_w);
            }
        }
        if (sv.mid_b < sv.mid_e) {
            const uint32_t c0 = sv.mid_b / kChunkSz;
            const uint32_t c1 = (sv.mid_e - 1) / kChunkSz;
            for (uint32_t ci = c0; ci <= c1; ++ci) sv.aabb.expand(chunks[ci].aabb);
        }
        return sv;
    }
};

}  // namespace interplan_fast
