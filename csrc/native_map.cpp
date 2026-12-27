// Direct parallel GeoPackage (.gpkg) WKB loader for NativeMap (zero GDAL/GeoPandas/GEOS overhead).
#include "native_map.hpp"
#include "sqlite_dyn.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>

namespace interplan_fast {

namespace {

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline uint32_t read_u32_be(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

inline double read_f64_le(const uint8_t* p) noexcept {
    double v;
    std::memcpy(&v, p, 8);
    return v;
}

inline double read_f64_be(const uint8_t* p) noexcept {
    uint64_t u = (static_cast<uint64_t>(p[0]) << 56) |
                 (static_cast<uint64_t>(p[1]) << 48) |
                 (static_cast<uint64_t>(p[2]) << 40) |
                 (static_cast<uint64_t>(p[3]) << 32) |
                 (static_cast<uint64_t>(p[4]) << 24) |
                 (static_cast<uint64_t>(p[5]) << 16) |
                 (static_cast<uint64_t>(p[6]) << 8) |
                 static_cast<uint64_t>(p[7]);
    double v;
    std::memcpy(&v, &u, 8);
    return v;
}

// WGS84 -> UTM Transverse Mercator (Krüger 6th-order / Karney 2011, exact to <10 nm vs PROJ).
struct UtmProjector {
    bool active{false};
    int target_epsg{0};
    double lon0_deg{0.0};
    double false_easting{500000.0};
    double false_northing{0.0};
    double k0_A{0.0};
    double e{0.0};
    double alpha[6]{};

    static UtmProjector from_epsg_str(const std::string& s) noexcept {
        UtmProjector u{};
        // Parse "epsg:326XX" (North) or "epsg:327XX" (South) case-insensitively
        int code = 0;
        size_t pos = s.find(':');
        const char* p = (pos != std::string::npos) ? (s.c_str() + pos + 1) : s.c_str();
        while (*p == ' ' || *p == '\t') ++p;
        while (*p >= '0' && *p <= '9') {
            code = code * 10 + (*p - '0');
            ++p;
        }
        int zone = 0;
        bool north = true;
        if (code >= 32601 && code <= 32660) {
            zone = code - 32600;
            north = true;
        } else if (code >= 32701 && code <= 32760) {
            zone = code - 32700;
            north = false;
        } else {
            return u;
        }
        u.active = true;
        u.target_epsg = code;
        u.lon0_deg = static_cast<double>((zone - 1) * 6 - 180 + 3);
        u.false_easting = 500000.0;
        u.false_northing = north ? 0.0 : 10000000.0;

        constexpr double a = 6378137.0;
        constexpr double f = 1.0 / 298.257223563;
        constexpr double k0 = 0.9996;
        const double n = f / (2.0 - f);
        const double n2 = n * n;
        const double n3 = n2 * n;
        const double n4 = n2 * n2;
        const double n5 = n4 * n;
        const double n6 = n4 * n2;
        const double A = (a / (1.0 + n)) * (1.0 + n2 / 4.0 + n4 / 64.0 + n6 / 256.0);
        u.k0_A = k0 * A;
        u.e = std::sqrt(f * (2.0 - f));
        u.alpha[0] = n / 2.0 - 2.0 * n2 / 3.0 + 5.0 * n3 / 16.0 + 41.0 * n4 / 180.0 - 127.0 * n5 / 288.0 + 7891.0 * n6 / 37800.0;
        u.alpha[1] = 13.0 * n2 / 48.0 - 3.0 * n3 / 5.0 + 557.0 * n4 / 1440.0 + 281.0 * n5 / 630.0 - 1983433.0 * n6 / 1935360.0;
        u.alpha[2] = 61.0 * n3 / 240.0 - 103.0 * n4 / 140.0 + 15061.0 * n5 / 26880.0 + 167603.0 * n6 / 181440.0;
        u.alpha[3] = 49561.0 * n4 / 161280.0 - 179.0 * n5 / 168.0 + 6601661.0 * n6 / 7257600.0;
        u.alpha[4] = 34729.0 * n5 / 80640.0 - 3418889.0 * n6 / 1995840.0;
        u.alpha[5] = 212378941.0 * n6 / 319334400.0;
        return u;
    }

    bool poly_valid{false};
    double lon_min{0.0}, lon_max{0.0}, lat_min{0.0}, lat_max{0.0};
    double lon_c{0.0}, inv_half_lon{0.0}, lat_c{0.0}, inv_half_lat{0.0};
    static constexpr int kDeg = 5;
    static constexpr int kN = kDeg + 1;
    double ce[kN][kN]{};
    double cn[kN][kN]{};

    inline Vec2 project_karney(double lon_deg, double lat_deg) const noexcept {
        constexpr double kDeg2Rad = kPi / 180.0;
        const double phi = lat_deg * kDeg2Rad;
        const double lam = (lon_deg - lon0_deg) * kDeg2Rad;
        const double tau = std::tan(phi);
        const double sigma = std::sinh(e * std::atanh(e * tau / std::sqrt(1.0 + tau * tau)));
        const double tau_p = tau * std::sqrt(1.0 + sigma * sigma) - sigma * std::sqrt(1.0 + tau * tau);
        const double c_lam = std::cos(lam);
        const double s_lam = std::sin(lam);
        const double xi_p = std::atan2(tau_p, c_lam);
        const double eta_p = std::asinh(s_lam / std::hypot(tau_p, c_lam));

        // Complex Clenshaw summation for sum_{k=1..6} alpha[k-1] * sin(2k * (xi_p + i*eta_p))
        const double sin_2xi = std::sin(2.0 * xi_p);
        const double cos_2xi = std::cos(2.0 * xi_p);
        const double sinh_2eta = std::sinh(2.0 * eta_p);
        const double cosh_2eta = std::cosh(2.0 * eta_p);
        const double r = 2.0 * cos_2xi * cosh_2eta;
        const double i = -2.0 * sin_2xi * sinh_2eta;

        double hr = 0.0, hr1 = 0.0, hr2 = 0.0;
        double hi = 0.0, hi1 = 0.0, hi2 = 0.0;
        for (int k = 5; k >= 0; --k) {
            hr2 = hr1; hi2 = hi1;
            hr1 = hr;  hi1 = hi;
            hr = alpha[k] + r * hr1 - i * hi1 - hr2;
            hi =            i * hr1 + r * hi1 - hi2;
        }
        const double s_r = sin_2xi * cosh_2eta;
        const double s_i = cos_2xi * sinh_2eta;
        const double xi = xi_p + (s_r * hr - s_i * hi);
        const double eta = eta_p + (s_r * hi + s_i * hr);
        return {false_easting + k0_A * eta, false_northing + k0_A * xi};
    }

    // Self-verified bivariate degree-5 Chebyshev/monomial UTM city-patch projector (< 1e-10 m vs Karney).
    void init_for_bounds(double min_lon, double max_lon, double min_lat, double max_lat) noexcept {
        poly_valid = false;
        if (!active) return;
        if (!std::isfinite(min_lon) || !std::isfinite(max_lon) || !std::isfinite(min_lat) || !std::isfinite(max_lat)) {
            return;
        }
        if (min_lon < -180.0 || max_lon > 180.0 || min_lat < -80.0 || max_lat > 84.0) return;
        if (max_lon < min_lon || max_lat < min_lat) return;
        const double dlon = max_lon - min_lon;
        const double dlat = max_lat - min_lat;
        if (dlon > 5.0 || dlat > 5.0) return;

        const double pad_lon = std::max(0.002, dlon * 0.02);
        const double pad_lat = std::max(0.002, dlat * 0.02);
        lon_min = std::max(-180.0, min_lon - pad_lon);
        lon_max = std::min(180.0, max_lon + pad_lon);
        lat_min = std::max(-80.0, min_lat - pad_lat);
        lat_max = std::min(84.0, max_lat + pad_lat);
        lon_c = 0.5 * (lon_min + lon_max);
        lat_c = 0.5 * (lat_min + lat_max);
        const double hl = 0.5 * (lon_max - lon_min);
        const double hb = 0.5 * (lat_max - lat_min);
        if (hl <= 0.0 || hb <= 0.0) return;
        inv_half_lon = 1.0 / hl;
        inv_half_lat = 1.0 / hb;

        double nodes[kN];
        double Tval[kN][kN];
        for (int k = 0; k < kN; ++k) {
            const double theta = kPi * (static_cast<double>(k) + 0.5) / static_cast<double>(kN);
            nodes[k] = std::cos(theta);
            for (int p = 0; p < kN; ++p) {
                Tval[p][k] = std::cos(static_cast<double>(p) * theta);
            }
        }
        double fe[kN][kN]{};
        double fn[kN][kN]{};
        for (int kx = 0; kx < kN; ++kx) {
            const double lon = lon_c + hl * nodes[kx];
            for (int ky = 0; ky < kN; ++ky) {
                const double lat = lat_c + hb * nodes[ky];
                const Vec2 pt = project_karney(lon, lat);
                fe[kx][ky] = pt.x;
                fn[kx][ky] = pt.y;
            }
        }

        double te[kN][kN]{};
        double tn[kN][kN]{};
        constexpr double kInvN = 2.0 / static_cast<double>(kN);
        for (int p = 0; p < kN; ++p) {
            const double sp = (p == 0) ? (0.5 * kInvN) : kInvN;
            for (int q = 0; q < kN; ++q) {
                const double sq = (q == 0) ? (0.5 * kInvN) : kInvN;
                double se = 0.0, sn = 0.0;
                for (int kx = 0; kx < kN; ++kx) {
                    const double tx = Tval[p][kx];
                    for (int ky = 0; ky < kN; ++ky) {
                        const double w = tx * Tval[q][ky];
                        se += w * fe[kx][ky];
                        sn += w * fn[kx][ky];
                    }
                }
                te[p][q] = se * sp * sq;
                tn[p][q] = sn * sp * sq;
            }
        }

        static constexpr double kChebMono[kN][kN] = {
            {1.0, 0.0, 0.0, 0.0, 0.0, 0.0},
            {0.0, 1.0, 0.0, 0.0, 0.0, 0.0},
            {-1.0, 0.0, 2.0, 0.0, 0.0, 0.0},
            {0.0, -3.0, 0.0, 4.0, 0.0, 0.0},
            {1.0, 0.0, -8.0, 0.0, 8.0, 0.0},
            {0.0, 5.0, 0.0, -20.0, 0.0, 16.0},
        };
        for (int i = 0; i < kN; ++i) {
            for (int j = 0; j < kN; ++j) {
                ce[i][j] = 0.0;
                cn[i][j] = 0.0;
            }
        }
        for (int p = 0; p < kN; ++p) {
            for (int q = 0; q < kN; ++q) {
                const double e_pq = te[p][q];
                const double n_pq = tn[p][q];
                for (int i = 0; i <= p; ++i) {
                    const double ci = kChebMono[p][i];
                    if (ci == 0.0) continue;
                    for (int j = 0; j <= q; ++j) {
                        const double cj = kChebMono[q][j];
                        if (cj == 0.0) continue;
                        const double m = ci * cj;
                        ce[i][j] += e_pq * m;
                        cn[i][j] += n_pq * m;
                    }
                }
            }
        }

        poly_valid = true;
        double max_err = 0.0;
        for (int ix = 0; ix <= 10; ++ix) {
            const double lon = lon_min + (lon_max - lon_min) * (static_cast<double>(ix) / 10.0);
            for (int iy = 0; iy <= 10; ++iy) {
                const double lat = lat_min + (lat_max - lat_min) * (static_cast<double>(iy) / 10.0);
                const Vec2 p = project(lon, lat);
                const Vec2 k = project_karney(lon, lat);
                max_err = std::max(max_err, std::max(std::fabs(p.x - k.x), std::fabs(p.y - k.y)));
            }
        }
        if (!(max_err < 1e-10)) {
            poly_valid = false;
        }
    }

    inline Vec2 project(double lon_deg, double lat_deg) const noexcept {
        if (poly_valid && lon_deg >= lon_min && lon_deg <= lon_max &&
            lat_deg >= lat_min && lat_deg <= lat_max) {
            const double u = (lon_deg - lon_c) * inv_half_lon;
            const double v = (lat_deg - lat_c) * inv_half_lat;
            double e_res = 0.0;
            double n_res = 0.0;
            for (int i = kDeg; i >= 0; --i) {
                double re = ce[i][kDeg];
                double rn = cn[i][kDeg];
                for (int j = kDeg - 1; j >= 0; --j) {
                    re = re * v + ce[i][j];
                    rn = rn * v + cn[i][j];
                }
                e_res = e_res * u + re;
                n_res = n_res * u + rn;
            }
            return {e_res, n_res};
        }
        return project_karney(lon_deg, lat_deg);
    }
};

// Strip GeoPackage Binary Header ('G', 'P', version, flags, srs_id, optional envelope) -> WKB pointer, size & srs_id.
inline bool strip_gpkg_header(
    const uint8_t* blob, int nbytes, const uint8_t*& wkb, size_t& wkb_len, int32_t& srs_id) noexcept {
    if (!blob || nbytes < 8) return false;
    if (blob[0] != 'G' || blob[1] != 'P') {
        wkb = blob;
        wkb_len = static_cast<size_t>(nbytes);
        srs_id = 0;
        return true;
    }
    const uint8_t flags = blob[3];
    const bool hdr_le = (flags & 0x01) != 0;
    srs_id = static_cast<int32_t>(hdr_le ? read_u32_le(blob + 4) : read_u32_be(blob + 4));
    const uint8_t env_type = (flags >> 1) & 0x07;
    size_t env_bytes = 0;
    if (env_type == 1) env_bytes = 32;
    else if (env_type == 2 || env_type == 3) env_bytes = 48;
    else if (env_type == 4) env_bytes = 64;
    const size_t hdr = 8 + env_bytes;
    if (hdr >= static_cast<size_t>(nbytes)) return false;
    wkb = blob + hdr;
    wkb_len = static_cast<size_t>(nbytes) - hdr;
    return true;
}

inline Vec2 maybe_project(double x, double y, int32_t srs_id, const UtmProjector& proj) noexcept {
    if (proj.active && srs_id == 4326) return proj.project(x, y);
    return {x, y};
}

inline void decode_wkb_type(
    uint32_t raw_type, uint32_t& gtype, bool& has_z, bool& has_m, bool& has_srid) noexcept {
    has_srid = (raw_type & 0x20000000U) != 0;
    const uint32_t masked = raw_type & 0x0FFFFFFFU;
    gtype = masked % 1000U;
    const uint32_t iso = masked / 1000U;
    has_z = (iso == 1U || iso == 3U || (raw_type & 0x80000000U) != 0);
    has_m = (iso == 2U || iso == 3U || (raw_type & 0x40000000U) != 0);
}

inline bool parse_wkb_linestring_endpoints(
    const uint8_t* blob, int nbytes, const UtmProjector& proj, Vec2& first_pt, Vec2& last_pt) noexcept {
    const uint8_t* p = nullptr;
    size_t len = 0;
    int32_t srs_id = 0;
    if (!strip_gpkg_header(blob, nbytes, p, len, srs_id) || len < 9) return false;
    const bool le = (p[0] == 1);
    const uint32_t raw_type = le ? read_u32_le(p + 1) : read_u32_be(p + 1);
    uint32_t gtype = 0;
    bool has_z = false, has_m = false, has_srid = false;
    decode_wkb_type(raw_type, gtype, has_z, has_m, has_srid);
    const size_t hdr_off = 5 + (has_srid ? 4 : 0);
    if (gtype != 2 || hdr_off + 4 > len) return false;
    const size_t stride = 16 + (has_z ? 8 : 0) + (has_m ? 8 : 0);
    const uint32_t npts = le ? read_u32_le(p + hdr_off) : read_u32_be(p + hdr_off);
    const size_t data_off = hdr_off + 4;
    if (npts == 0 || static_cast<size_t>(npts) > (len - data_off) / stride) return false;
    const uint8_t* p0 = p + data_off;
    const uint8_t* p1 = p + data_off + static_cast<size_t>(npts - 1) * stride;
    first_pt = maybe_project(
        le ? read_f64_le(p0) : read_f64_be(p0),
        le ? read_f64_le(p0 + 8) : read_f64_be(p0 + 8),
        srs_id, proj);
    last_pt = maybe_project(
        le ? read_f64_le(p1) : read_f64_be(p1),
        le ? read_f64_le(p1 + 8) : read_f64_be(p1 + 8),
        srs_id, proj);
    return true;
}

inline bool parse_wkb_linestring(
    const uint8_t* blob, int nbytes, const UtmProjector& proj, std::vector<Vec2>& pts) {
    const uint8_t* p = nullptr;
    size_t len = 0;
    int32_t srs_id = 0;
    if (!strip_gpkg_header(blob, nbytes, p, len, srs_id) || len < 9) return false;
    const bool le = (p[0] == 1);
    const uint32_t raw_type = le ? read_u32_le(p + 1) : read_u32_be(p + 1);
    uint32_t gtype = 0;
    bool has_z = false, has_m = false, has_srid = false;
    decode_wkb_type(raw_type, gtype, has_z, has_m, has_srid);
    const size_t hdr_off = 5 + (has_srid ? 4 : 0);
    if (gtype != 2 || hdr_off + 4 > len) return false;  // LineString
    const size_t stride = 16 + (has_z ? 8 : 0) + (has_m ? 8 : 0);
    const uint32_t npts = le ? read_u32_le(p + hdr_off) : read_u32_be(p + hdr_off);
    const size_t data_off = hdr_off + 4;
    if (static_cast<size_t>(npts) > (len - data_off) / stride) return false;
    pts.resize(npts);
    const uint8_t* cur = p + data_off;
    for (uint32_t i = 0; i < npts; ++i) {
        const double x = le ? read_f64_le(cur) : read_f64_be(cur);
        const double y = le ? read_f64_le(cur + 8) : read_f64_be(cur + 8);
        pts[i] = maybe_project(x, y, srs_id, proj);
        cur += stride;
    }
    return true;
}

inline bool parse_wkb_polygon_at(
    const uint8_t* p, size_t len, size_t& pos, int32_t srs_id, const UtmProjector& proj, Polygon2D& out) {
    if (pos + 9 > len) return false;
    const bool le = (p[pos] == 1);
    const uint32_t raw_type = le ? read_u32_le(p + pos + 1) : read_u32_be(p + pos + 1);
    uint32_t gtype = 0;
    bool has_z = false, has_m = false, has_srid = false;
    decode_wkb_type(raw_type, gtype, has_z, has_m, has_srid);
    const size_t hdr_off = pos + 5 + (has_srid ? 4 : 0);
    if (gtype != 3 || hdr_off + 4 > len) return false;
    const size_t stride = 16 + (has_z ? 8 : 0) + (has_m ? 8 : 0);
    const uint32_t nrings = le ? read_u32_le(p + hdr_off) : read_u32_be(p + hdr_off);
    pos = hdr_off + 4;
    out.exterior.clear();
    out.holes.clear();
    for (uint32_t r = 0; r < nrings; ++r) {
        if (pos + 4 > len) return false;
        const uint32_t npts = le ? read_u32_le(p + pos) : read_u32_be(p + pos);
        pos += 4;
        if (static_cast<size_t>(npts) > (len - pos) / stride) return false;
        std::vector<Vec2> ring(npts);
        for (uint32_t i = 0; i < npts; ++i) {
            const double x = le ? read_f64_le(p + pos) : read_f64_be(p + pos);
            const double y = le ? read_f64_le(p + pos + 8) : read_f64_be(p + pos + 8);
            ring[i] = maybe_project(x, y, srs_id, proj);
            pos += stride;
        }
        // Drop closing duplicate vertex if identical to first
        if (ring.size() > 1 && ring.back().x == ring.front().x && ring.back().y == ring.front().y) {
            ring.pop_back();
        }
        if (r == 0) out.exterior = std::move(ring);
        else out.holes.push_back(std::move(ring));
    }
    out.build_aabb();
    return !out.exterior.empty();
}

inline bool parse_wkb_polygons(
    const uint8_t* blob, int nbytes, const UtmProjector& proj, std::vector<Polygon2D>& out_polys) {
    const uint8_t* p = nullptr;
    size_t len = 0;
    int32_t srs_id = 0;
    if (!strip_gpkg_header(blob, nbytes, p, len, srs_id) || len < 9) return false;
    const bool le = (p[0] == 1);
    const uint32_t raw_type = le ? read_u32_le(p + 1) : read_u32_be(p + 1);
    uint32_t gtype = 0;
    bool has_z = false, has_m = false, has_srid = false;
    decode_wkb_type(raw_type, gtype, has_z, has_m, has_srid);
    if (gtype == 3) {
        size_t pos = 0;
        Polygon2D poly;
        if (parse_wkb_polygon_at(p, len, pos, srs_id, proj, poly)) {
            out_polys.push_back(std::move(poly));
            return true;
        }
        return false;
    }
    if (gtype == 6) {  // MultiPolygon
        const size_t hdr_off = 5 + (has_srid ? 4 : 0);
        if (hdr_off + 4 > len) return false;
        const uint32_t npolys = le ? read_u32_le(p + hdr_off) : read_u32_be(p + hdr_off);
        size_t pos = hdr_off + 4;
        const size_t orig_sz = out_polys.size();
        for (uint32_t i = 0; i < npolys; ++i) {
            Polygon2D poly;
            if (!parse_wkb_polygon_at(p, len, pos, srs_id, proj, poly)) {
                out_polys.resize(orig_sz);
                return false;
            }
            out_polys.push_back(std::move(poly));
        }
        return out_polys.size() > orig_sz;
    }
    return false;
}

inline bool parse_wkb_single_polygon(
    const uint8_t* blob, int nbytes, const UtmProjector& proj, Polygon2D& out) {
    std::vector<Polygon2D> tmp;
    if (!parse_wkb_polygons(blob, nbytes, proj, tmp) || tmp.empty()) return false;
    out = std::move(tmp[0]);
    return true;
}

inline std::vector<int64_t> parse_csv_i64(const std::string& s) {
    std::vector<int64_t> out;
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        while (i < n && (s[i] == ' ' || s[i] == ',' || s[i] == '\t')) ++i;
        if (i >= n) break;
        bool neg = false;
        if (s[i] == '-') { neg = true; ++i; }
        int64_t val = 0;
        bool any = false;
        while (i < n && s[i] >= '0' && s[i] <= '9') {
            val = val * 10 + (s[i] - '0');
            any = true;
            ++i;
        }
        if (any) out.push_back(neg ? -val : val);
        while (i < n && s[i] != ',') ++i;
    }
    return out;
}

struct MapCacheKey {
    std::string path;
    uint64_t ino{0};
    uint64_t size{0};
    int64_t mtime_ns{0};
    bool operator==(const MapCacheKey& o) const noexcept {
        return ino == o.ino && size == o.size && mtime_ns == o.mtime_ns && path == o.path;
    }
};

struct MapCacheKeyHash {
    size_t operator()(const MapCacheKey& k) const noexcept {
        size_t h = std::hash<std::string>{}(k.path);
        h ^= std::hash<uint64_t>{}(k.ino) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<uint64_t>{}(k.size) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>{}(k.mtime_ns) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

std::mutex g_map_cache_mu;
std::unordered_map<MapCacheKey, std::shared_ptr<const NativeMap>, MapCacheKeyHash> g_map_cache;

}  // namespace

void SpatialGrid::build(const std::vector<AABB>& boxes, double cell_sz) {
    cell_size = cell_sz;
    inv_cell = 1.0 / cell_sz;
    if (boxes.empty()) {
        nx = ny = 0;
        cell_offsets.clear();
        cell_items.clear();
        return;
    }
    AABB total;
    for (const auto& b : boxes) {
        if (std::isfinite(b.x0) && std::isfinite(b.y0) && std::isfinite(b.x1) && std::isfinite(b.y1)) total.expand(b);
    }
    if (!std::isfinite(total.x0) || !std::isfinite(total.y0) || !std::isfinite(total.x1) || !std::isfinite(total.y1)) {
        nx = ny = 0;
        cell_offsets.clear();
        cell_items.clear();
        return;
    }
    min_x = total.x0 - 1.0;
    min_y = total.y0 - 1.0;
    const double span_x = total.x1 - min_x + 1.0;
    const double span_y = total.y1 - min_y + 1.0;
    if (!std::isfinite(span_x) || !std::isfinite(span_y) || !(cell_size > 0.0) || !std::isfinite(inv_cell)) {
        nx = ny = 0;
        cell_offsets.clear();
        cell_items.clear();
        return;
    }
    double dnx = std::max(1.0, std::ceil(span_x * inv_cell));
    double dny = std::max(1.0, std::ceil(span_y * inv_cell));
    // Cap grid dimensions to avoid pathological allocation or int overflow on outlier coordinates
    if (!std::isfinite(dnx) || !std::isfinite(dny) || dnx * dny > 4000000.0) {
        const double span = std::max(total.x1 - total.x0, total.y1 - total.y0);
        if (!std::isfinite(span) || span <= 0.0) {
            nx = ny = 0;
            cell_offsets.clear();
            cell_items.clear();
            return;
        }
        cell_size = std::max(cell_sz, span / 1500.0);
        inv_cell = 1.0 / cell_size;
        dnx = std::max(1.0, std::ceil(span_x * inv_cell));
        dny = std::max(1.0, std::ceil(span_y * inv_cell));
        if (!std::isfinite(dnx) || !std::isfinite(dny) || dnx * dny > 4000000.0) {
            nx = ny = 0;
            cell_offsets.clear();
            cell_items.clear();
            return;
        }
    }
    nx = static_cast<int>(dnx);
    ny = static_cast<int>(dny);
    const double max_ix = static_cast<double>(nx - 1);
    const double max_iy = static_cast<double>(ny - 1);
    const size_t ncells = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    std::vector<uint32_t> counts(ncells, 0);
    for (const auto& b : boxes) {
        if (!std::isfinite(b.x0) || !std::isfinite(b.y0) || !std::isfinite(b.x1) || !std::isfinite(b.y1)) continue;
        const int ix0 = static_cast<int>(std::clamp(std::floor((b.x0 - min_x) * inv_cell), 0.0, max_ix));
        const int iy0 = static_cast<int>(std::clamp(std::floor((b.y0 - min_y) * inv_cell), 0.0, max_iy));
        const int ix1 = static_cast<int>(std::clamp(std::floor((b.x1 - min_x) * inv_cell), 0.0, max_ix));
        const int iy1 = static_cast<int>(std::clamp(std::floor((b.y1 - min_y) * inv_cell), 0.0, max_iy));
        for (int iy = iy0; iy <= iy1; ++iy) {
            const size_t row = static_cast<size_t>(iy) * static_cast<size_t>(nx);
            for (int ix = ix0; ix <= ix1; ++ix) {
                counts[row + static_cast<size_t>(ix)]++;
            }
        }
    }
    cell_offsets.resize(ncells + 1);
    uint32_t acc = 0;
    for (size_t c = 0; c < ncells; ++c) {
        cell_offsets[c] = acc;
        acc += counts[c];
        counts[c] = cell_offsets[c];
    }
    cell_offsets[ncells] = acc;
    cell_items.resize(acc);
    for (int32_t idx = 0; idx < static_cast<int32_t>(boxes.size()); ++idx) {
        const auto& b = boxes[static_cast<size_t>(idx)];
        if (!std::isfinite(b.x0) || !std::isfinite(b.y0) || !std::isfinite(b.x1) || !std::isfinite(b.y1)) continue;
        const int ix0 = static_cast<int>(std::clamp(std::floor((b.x0 - min_x) * inv_cell), 0.0, max_ix));
        const int iy0 = static_cast<int>(std::clamp(std::floor((b.y0 - min_y) * inv_cell), 0.0, max_iy));
        const int ix1 = static_cast<int>(std::clamp(std::floor((b.x1 - min_x) * inv_cell), 0.0, max_ix));
        const int iy1 = static_cast<int>(std::clamp(std::floor((b.y1 - min_y) * inv_cell), 0.0, max_iy));
        for (int iy = iy0; iy <= iy1; ++iy) {
            const size_t row = static_cast<size_t>(iy) * static_cast<size_t>(nx);
            for (int ix = ix0; ix <= ix1; ++ix) {
                cell_items[counts[row + static_cast<size_t>(ix)]++] = idx;
            }
        }
    }
}

void SpatialGrid::query_aabb(
    const AABB& q, std::vector<int32_t>& out, std::vector<uint32_t>& stamp, uint32_t cur_stamp) const {
    out.clear();
    if (nx <= 0 || ny <= 0 ||
        !std::isfinite(q.x0) || !std::isfinite(q.y0) ||
        !std::isfinite(q.x1) || !std::isfinite(q.y1) ||
        q.x1 < q.x0 || q.y1 < q.y0) {
        return;
    }
    const double fx0 = std::floor((q.x0 - min_x) * inv_cell);
    const double fy0 = std::floor((q.y0 - min_y) * inv_cell);
    const double fx1 = std::floor((q.x1 - min_x) * inv_cell);
    const double fy1 = std::floor((q.y1 - min_y) * inv_cell);
    if (fx1 < 0.0 || fy1 < 0.0 || fx0 >= static_cast<double>(nx) || fy0 >= static_cast<double>(ny)) {
        return;
    }
    const int ix0 = static_cast<int>(std::clamp(fx0, 0.0, static_cast<double>(nx - 1)));
    const int iy0 = static_cast<int>(std::clamp(fy0, 0.0, static_cast<double>(ny - 1)));
    const int ix1 = static_cast<int>(std::clamp(fx1, 0.0, static_cast<double>(nx - 1)));
    const int iy1 = static_cast<int>(std::clamp(fy1, 0.0, static_cast<double>(ny - 1)));
    for (int iy = iy0; iy <= iy1; ++iy) {
        const size_t row = static_cast<size_t>(iy) * static_cast<size_t>(nx);
        for (int ix = ix0; ix <= ix1; ++ix) {
            const size_t c = row + static_cast<size_t>(ix);
            const uint32_t b = cell_offsets[c];
            const uint32_t e = cell_offsets[c + 1];
            for (uint32_t k = b; k < e; ++k) {
                const int32_t item = cell_items[k];
                if (stamp[static_cast<size_t>(item)] != cur_stamp) {
                    stamp[static_cast<size_t>(item)] = cur_stamp;
                    out.push_back(item);
                }
            }
        }
    }
}

void NativeMap::get_lanes_at(double x, double y, std::vector<int32_t>& out) const {
    out.clear();
    const int32_t *b = nullptr, *e = nullptr;
    lane_grid.query_point(x, y, b, e);
    for (const int32_t* p = b; p != e; ++p) {
        const int32_t idx = *p;
        if (edges[static_cast<size_t>(idx)].polygon.contains(x, y)) {
            out.push_back(idx);
        }
    }
}

void NativeMap::get_lane_connectors_at(double x, double y, std::vector<int32_t>& out) const {
    out.clear();
    const int32_t *b = nullptr, *e = nullptr;
    lc_grid.query_point(x, y, b, e);
    for (const int32_t* p = b; p != e; ++p) {
        const int32_t edge_idx = num_lanes + *p;
        if (edges[static_cast<size_t>(edge_idx)].polygon.contains(x, y)) {
            out.push_back(edge_idx);
        }
    }
}

bool NativeMap::is_in_intersection(double x, double y) const noexcept {
    const int32_t *b = nullptr, *e = nullptr;
    intersection_grid.query_point(x, y, b, e);
    for (const int32_t* p = b; p != e; ++p) {
        if (intersections[static_cast<size_t>(*p)].contains(x, y)) return true;
    }
    return false;
}

bool NativeMap::is_in_drivable_area(double x, double y) const noexcept {
    const int32_t *b = nullptr, *e = nullptr;
    drivable_grid.query_point(x, y, b, e);
    for (const int32_t* p = b; p != e; ++p) {
        if (drivable_areas[static_cast<size_t>(*p)].contains(x, y)) return true;
    }
    return false;
}

double NativeMap::dist_to_drivable_area(double x, double y, double max_search_r) const noexcept {
    if (!std::isfinite(x) || !std::isfinite(y)) {
        return (std::isnan(x) || std::isnan(y)) ? std::numeric_limits<double>::quiet_NaN()
                                                : std::numeric_limits<double>::infinity();
    }
    if (is_in_drivable_area(x, y)) return 0.0;
    if (drivable_areas.empty()) return std::numeric_limits<double>::infinity();
    double best = std::numeric_limits<double>::infinity();
    bool need_full_scan = (drivable_grid.nx <= 0 || drivable_grid.ny <= 0);
    if (!need_full_scan) {
        const double dcx = std::floor((x - drivable_grid.min_x) * drivable_grid.inv_cell);
        const double dcy = std::floor((y - drivable_grid.min_y) * drivable_grid.inv_cell);
        const double dr = std::max(1.0, std::ceil(std::max(0.0, max_search_r) * drivable_grid.inv_cell));
        if (!std::isfinite(dcx) || !std::isfinite(dcy) || !std::isfinite(dr) ||
            dcx + dr < 0.0 || dcy + dr < 0.0 ||
            dcx - dr >= static_cast<double>(drivable_grid.nx) ||
            dcy - dr >= static_cast<double>(drivable_grid.ny)) {
            need_full_scan = true;
        } else {
            const int ix0 = static_cast<int>(std::clamp(dcx - dr, 0.0, static_cast<double>(drivable_grid.nx - 1)));
            const int iy0 = static_cast<int>(std::clamp(dcy - dr, 0.0, static_cast<double>(drivable_grid.ny - 1)));
            const int ix1 = static_cast<int>(std::clamp(dcx + dr, 0.0, static_cast<double>(drivable_grid.nx - 1)));
            const int iy1 = static_cast<int>(std::clamp(dcy + dr, 0.0, static_cast<double>(drivable_grid.ny - 1)));
            for (int iy = iy0; iy <= iy1; ++iy) {
                const size_t row = static_cast<size_t>(iy) * static_cast<size_t>(drivable_grid.nx);
                for (int ix = ix0; ix <= ix1; ++ix) {
                    const size_t c = row + static_cast<size_t>(ix);
                    const uint32_t b = drivable_grid.cell_offsets[c];
                    const uint32_t e = drivable_grid.cell_offsets[c + 1];
                    for (uint32_t k = b; k < e; ++k) {
                        const auto& poly = drivable_areas[static_cast<size_t>(drivable_grid.cell_items[k])];
                        if (poly.aabb.min_dist_sq(x, y) >= best * best) continue;
                        const double d = poly.distance_to_point(x, y);
                        if (d < best) best = d;
                    }
                }
            }
            // Only certified globally optimal if the disk B((x,y), best) lies completely inside the searched cells.
            const double inf = std::numeric_limits<double>::infinity();
            const double bx0 = (ix0 == 0) ? -inf : (drivable_grid.min_x + static_cast<double>(ix0) * drivable_grid.cell_size);
            const double bx1 = (ix1 == drivable_grid.nx - 1) ? inf : (drivable_grid.min_x + static_cast<double>(ix1 + 1) * drivable_grid.cell_size);
            const double by0 = (iy0 == 0) ? -inf : (drivable_grid.min_y + static_cast<double>(iy0) * drivable_grid.cell_size);
            const double by1 = (iy1 == drivable_grid.ny - 1) ? inf : (drivable_grid.min_y + static_cast<double>(iy1 + 1) * drivable_grid.cell_size);
            const double certified_r = std::min(std::min(x - bx0, bx1 - x), std::min(y - by0, by1 - y));
            need_full_scan = (!std::isfinite(best) || best > certified_r);
        }
    }
    if (need_full_scan) {
        for (const auto& poly : drivable_areas) {
            if (poly.aabb.min_dist_sq(x, y) >= best * best) continue;
            const double d = poly.distance_to_point(x, y);
            if (d < best) best = d;
        }
    }
    return best;
}

int32_t NativeMap::get_one_roadblock_at(double x, double y) const noexcept {
    const int32_t *b = nullptr, *e = nullptr;
    rb_grid.query_point(x, y, b, e);
    for (const int32_t* p = b; p != e; ++p) {
        if (roadblocks[static_cast<size_t>(*p)].polygon.contains(x, y)) return *p;
    }
    rbc_grid.query_point(x, y, b, e);
    for (const int32_t* p = b; p != e; ++p) {
        const int32_t rb_idx = num_roadblocks + *p;
        if (roadblocks[static_cast<size_t>(rb_idx)].polygon.contains(x, y)) return rb_idx;
    }
    return -1;
}

void NativeMap::get_proximal_roadblocks(double x, double y, double radius, std::vector<int32_t>& out) const {
    out.clear();
    const AABB q{x - radius, y - radius, x + radius, y + radius};
    const double r2 = radius * radius;
    std::vector<int32_t> cand;
    std::vector<uint32_t> stamp(static_cast<size_t>(std::max(num_roadblocks, num_roadblock_connectors)), 0);
    rb_grid.query_aabb(q, cand, stamp, 1);
    for (int32_t idx : cand) {
        const auto& rb = roadblocks[static_cast<size_t>(idx)];
        if (rb.polygon.aabb.min_dist_sq(x, y) <= r2 && rb.polygon.distance_to_point(x, y) <= radius) {
            out.push_back(idx);
        }
    }
    rbc_grid.query_aabb(q, cand, stamp, 2);
    for (int32_t idx : cand) {
        const int32_t rb_idx = num_roadblocks + idx;
        const auto& rb = roadblocks[static_cast<size_t>(rb_idx)];
        if (rb.polygon.aabb.min_dist_sq(x, y) <= r2 && rb.polygon.distance_to_point(x, y) <= radius) {
            out.push_back(rb_idx);
        }
    }
}

std::pair<int32_t, double> NativeMap::get_starting_segment(double x, double y, double heading) const noexcept {
    int32_t stack_cands[64];
    std::vector<int32_t> heap_cands;
    int n_cands = 0;
    auto push_cand = [&](int32_t eid) {
        if (heap_cands.empty()) {
            if (n_cands < 64) {
                stack_cands[n_cands++] = eid;
                return;
            }
            heap_cands.assign(stack_cands, stack_cands + n_cands);
        }
        heap_cands.push_back(eid);
        ++n_cands;
    };
    const int32_t *b = nullptr, *e = nullptr;
    lane_grid.query_point(x, y, b, e);
    for (const int32_t* p = b; p != e; ++p) {
        if (edges[static_cast<size_t>(*p)].polygon.contains(x, y)) {
            push_cand(*p);
        }
    }
    if (n_cands == 0 && is_in_intersection(x, y)) {
        lc_grid.query_point(x, y, b, e);
        for (const int32_t* p = b; p != e; ++p) {
            const int32_t edge_idx = num_lanes + *p;
            if (edges[static_cast<size_t>(edge_idx)].polygon.contains(x, y)) {
                push_cand(edge_idx);
            }
        }
    }
    if (n_cands == 0) return {-1, 0.0};
    const int32_t* cands = heap_cands.empty() ? stack_cands : heap_cands.data();
    if (n_cands == 1) {
        return {cands[0], edges[static_cast<size_t>(cands[0])].baseline.project(x, y)};
    }
    int32_t best = cands[0];
    double best_diff = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n_cands; ++i) {
        const Pose2D np = edges[static_cast<size_t>(cands[i])].baseline.nearest_pose(x, y);
        const double d = std::abs(np.heading - heading);
        if (d < best_diff) {
            best_diff = d;
            best = cands[i];
        }
    }
    return {best, edges[static_cast<size_t>(best)].baseline.project(x, y)};
}

std::pair<int32_t, double> NativeMap::get_starting_segment_with_corners(const OBB& box) const noexcept {
    auto res = get_starting_segment(box.cx, box.cy, box.heading);
    if (res.first >= 0) return res;
    bool use_lc = false;
    const int32_t *b = nullptr, *e = nullptr;
    lane_grid.query_point(box.cx, box.cy, b, e);
    bool in_lane = false;
    for (const int32_t* p = b; p != e; ++p) {
        if (edges[static_cast<size_t>(*p)].polygon.contains(box.cx, box.cy)) { in_lane = true; break; }
    }
    if (!in_lane) {
        if (!is_in_intersection(box.cx, box.cy)) return {-1, 0.0};
        use_lc = true;
    }
    for (int ci = 0; ci < 4; ++ci) {
        const double x = box.corners[ci].x, y = box.corners[ci].y;
        int32_t stack_cands[64];
        std::vector<int32_t> heap_cands;
        int n_cands = 0;
        auto push_cand = [&](int32_t eid) {
            if (heap_cands.empty()) {
                if (n_cands < 64) {
                    stack_cands[n_cands++] = eid;
                    return;
                }
                heap_cands.assign(stack_cands, stack_cands + n_cands);
            }
            heap_cands.push_back(eid);
            ++n_cands;
        };
        if (!use_lc) {
            lane_grid.query_point(x, y, b, e);
            for (const int32_t* p = b; p != e; ++p) {
                if (edges[static_cast<size_t>(*p)].polygon.contains(x, y)) push_cand(*p);
            }
        } else {
            lc_grid.query_point(x, y, b, e);
            for (const int32_t* p = b; p != e; ++p) {
                const int32_t eidx = num_lanes + *p;
                if (edges[static_cast<size_t>(eidx)].polygon.contains(x, y)) push_cand(eidx);
            }
        }
        if (n_cands > 0) {
            const int32_t* cands = heap_cands.empty() ? stack_cands : heap_cands.data();
            int32_t best = cands[0];
            double best_diff = std::numeric_limits<double>::infinity();
            for (int i = 0; i < n_cands; ++i) {
                const Pose2D np = edges[static_cast<size_t>(cands[i])].baseline.nearest_pose(box.cx, box.cy);
                const double d = std::abs(np.heading - box.heading);
                if (d < best_diff) { best_diff = d; best = cands[i]; }
            }
            return {best, edges[static_cast<size_t>(best)].baseline.project(box.cx, box.cy)};
        }
    }
    return {-1, 0.0};
}

void NativeMap::get_current_route_objects(double x, double y, std::vector<int32_t>& out) const {
    get_lanes_at(x, y, out);
    if (!out.empty()) return;
    get_lane_connectors_at(x, y, out);
}

int32_t NativeMap::get_nearest_lane(double x, double y) const noexcept {
    int32_t best = -1;
    double best_d = std::numeric_limits<double>::infinity();
    for (int32_t i = 0; i < num_lanes; ++i) {
        const auto& poly = edges[static_cast<size_t>(i)].polygon;
        if (poly.aabb.min_dist_sq(x, y) >= best_d * best_d) continue;
        const double d = poly.distance_to_point(x, y);
        if (d < best_d) {
            best_d = d;
            best = i;
        }
    }
    return best;
}

std::string resolve_gpkg_path(const std::string& map_root, const std::string& map_version, const std::string& map_name) {
    namespace fs = std::filesystem;
    const fs::path base = fs::path(map_root) / map_name;
    if (!fs::exists(base)) return {};
    // 1. Honor exact requested map_version first (matches nuplan._fast.native_eval._resolve_local_gpkg_path)
    if (!map_version.empty()) {
        const fs::path exact_ver = base / map_version / "map.gpkg";
        if (fs::is_regular_file(exact_ver)) return exact_ver.string();
        const fs::path ver_file = base / (map_version + ".gpkg");
        if (fs::is_regular_file(ver_file)) return ver_file.string();
    }
    // 2. Direct map.gpkg under map_root/map_name
    const fs::path direct = base / "map.gpkg";
    if (fs::is_regular_file(direct)) return direct.string();
    // 3. Deterministic lexicographical fallback across version subdirectories
    std::vector<fs::path> subdirs;
    for (const auto& entry : fs::directory_iterator(base)) {
        if (entry.is_directory()) subdirs.push_back(entry.path());
    }
    std::sort(subdirs.begin(), subdirs.end());
    for (const auto& sd : subdirs) {
        const fs::path cand = sd / "map.gpkg";
        if (fs::is_regular_file(cand)) return cand.string();
    }
    return {};
}

std::shared_ptr<const NativeMap> load_native_map(const std::string& gpkg_path, int num_threads) {
    struct stat st{};
    if (::stat(gpkg_path.c_str(), &st) != 0) return nullptr;
    MapCacheKey ckey{gpkg_path, static_cast<uint64_t>(st.st_ino), static_cast<uint64_t>(st.st_size),
                     static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL + static_cast<int64_t>(st.st_mtim.tv_nsec)};
    {
        std::lock_guard<std::mutex> lk(g_map_cache_mu);
        auto it = g_map_cache.find(ckey);
        if (it != g_map_cache.end()) return it->second;
    }

    if (!get_sqlite3_api().available) return nullptr;

    // Open ONE read-only immutable SQLite connection per GPKG!
    // Opening multiple connections to the same .gpkg concurrently triggers global sqlite_master
    // schema-parse mutex contention (~260ms). One connection parses sqlite_master ONCE (~2.7ms)
    // and copies raw WKB blobs in ~30-45ms, then ALL threads decode WKB + Kruger UTM in parallel!
    SqliteReadConn conn(gpkg_path);
    if (!conn.ok()) return nullptr;

    // Read target projected CRS (e.g., epsg:32648 / epsg:32611) from GPKG meta table
    UtmProjector proj{};
    {
        SqliteStmt mst(conn, "SELECT value FROM meta WHERE key = 'projectedCoordSystem' LIMIT 1");
        if (mst.step_row()) {
            const std::string crs_str = mst.col_str(0);
            proj = UtmProjector::from_epsg_str(crs_str);
            if (!proj.active) return nullptr;  // unsupported non-UTM projection -> clean fallback
        }
    }
    if (proj.active) {
        SqliteStmt gst(
            conn,
            "SELECT MIN(min_x), MAX(max_x), MIN(min_y), MAX(max_y) FROM gpkg_contents "
            "WHERE srs_id = 4326 AND min_x IS NOT NULL AND max_x IS NOT NULL "
            "AND min_y IS NOT NULL AND max_y IS NOT NULL");
        if (gst.step_row() && !gst.is_null(0) && !gst.is_null(1) && !gst.is_null(2) && !gst.is_null(3)) {
            proj.init_for_bounds(gst.col_f64(0), gst.col_f64(1), gst.col_f64(2), gst.col_f64(3));
        }
    }

    // Parallel table reads from read-only GPKG SQLite!
    // Decouple fast raw WKB blob copy from multi-threaded WKB decode + Kruger UTM projection!
    struct BlobSlice {
        size_t off{0};
        int len{0};
    };
    struct BlobArena {
        std::vector<uint8_t> data;
        BlobSlice push(const uint8_t* p, int n) {
            if (!p || n <= 0) return {0, 0};
            const size_t off = data.size();
            data.insert(data.end(), p, p + n);
            return {off, n};
        }
    };

    struct LaneRow {
        int64_t fid, lane_group_fid, left_bnd, right_bnd;
        int32_t lane_index;
        double speed_limit;
        bool has_speed;
        BlobSlice blob;
        Polygon2D poly;
    };
    struct LcRow {
        int64_t fid, entry_lane, exit_lane, rbc_fid;
        double speed_limit;
        bool has_speed;
        std::string tl_stop_fids;
    };
    struct LcPolyRow {
        int64_t lc_fid, left_bnd, right_bnd;
        BlobSlice blob;
        Polygon2D poly;
    };
    struct RbRow {
        int64_t fid;
        BlobSlice blob;
        Polygon2D poly;
    };
    struct RbcRow {
        int64_t fid, from_lg, to_lg;
        BlobSlice blob;
        Polygon2D poly;
    };
    struct BlRow {
        int64_t lane_fid, lc_fid;
        bool has_lane, has_lc;
        BlobSlice blob;
        Polyline2D poly;
    };
    struct BndRow {
        int64_t fid;
        Vec2 p0, p1;
        bool valid;
    };

    BlobArena lane_arena, lc_poly_arena, rb_arena, rbc_arena, bl_arena;
    std::vector<LaneRow> lane_rows;
    std::vector<LcRow> lc_rows;
    std::vector<LcPolyRow> lc_poly_rows;
    std::vector<RbRow> rb_rows;
    std::vector<RbcRow> rbc_rows;
    std::vector<BlRow> bl_rows;
    std::vector<BndRow> bnd_rows;
    std::vector<NativeStopLine> stop_rows;
    std::vector<Polygon2D> inter_rows;
    std::vector<Polygon2D> road_seg_rows;
    std::vector<Polygon2D> gen_driv_rows;
    std::vector<Polygon2D> carpark_rows;

    // Sequential single-connection table reads (zero SQLite lock/schema contention!)
    {
        lane_arena.data.reserve(1024 * 1024);
        SqliteStmt st(conn, "SELECT fid, geom, lane_group_fid, lane_index, left_boundary_fid, right_boundary_fid, speed_limit_mps FROM lanes_polygons");
        while (st.step_row()) {
            LaneRow r{};
            r.fid = st.col_i64(0);
            int nb = 0;
            const uint8_t* blob = st.col_blob(1, nb);
            r.blob = lane_arena.push(blob, nb);
            r.lane_group_fid = st.col_i64(2);
            r.lane_index = static_cast<int32_t>(st.col_i64(3));
            r.left_bnd = st.is_null(4) ? -1 : st.col_i64(4);
            r.right_bnd = st.is_null(5) ? -1 : st.col_i64(5);
            r.has_speed = !st.is_null(6);
            r.speed_limit = r.has_speed ? st.col_f64(6) : 0.0;
            if (r.has_speed && !std::isfinite(r.speed_limit)) { r.has_speed = false; r.speed_limit = 0.0; }
            lane_rows.push_back(std::move(r));
        }
    }
    {
        SqliteStmt st(conn, "SELECT fid, entry_lane_fid, exit_lane_fid, lane_group_connector_fid, traffic_light_stop_line_fids, speed_limit_mps FROM lane_connectors");
        while (st.step_row()) {
            LcRow r{};
            r.fid = st.col_i64(0);
            r.entry_lane = st.is_null(1) ? -1 : st.col_i64(1);
            r.exit_lane = st.is_null(2) ? -1 : st.col_i64(2);
            r.rbc_fid = st.is_null(3) ? -1 : st.col_i64(3);
            r.tl_stop_fids = st.col_str(4);
            r.has_speed = !st.is_null(5);
            r.speed_limit = r.has_speed ? st.col_f64(5) : 0.0;
            if (r.has_speed && !std::isfinite(r.speed_limit)) { r.has_speed = false; r.speed_limit = 0.0; }
            lc_rows.push_back(std::move(r));
        }
    }
    {
        lc_poly_arena.data.reserve(12 * 1024 * 1024);
        SqliteStmt st2(conn, "SELECT lane_connector_fid, geom, left_boundary_fid, right_boundary_fid FROM gen_lane_connectors_scaled_width_polygons");
        while (st2.step_row()) {
            LcPolyRow r{};
            r.lc_fid = st2.col_i64(0);
            int nb = 0;
            const uint8_t* blob = st2.col_blob(1, nb);
            r.blob = lc_poly_arena.push(blob, nb);
            r.left_bnd = st2.is_null(2) ? -1 : st2.col_i64(2);
            r.right_bnd = st2.is_null(3) ? -1 : st2.col_i64(3);
            lc_poly_rows.push_back(std::move(r));
        }
    }
    {
        rb_arena.data.reserve(512 * 1024);
        rbc_arena.data.reserve(4 * 1024 * 1024);
        SqliteStmt st(conn, "SELECT fid, geom FROM lane_groups_polygons");
        while (st.step_row()) {
            RbRow r{};
            r.fid = st.col_i64(0);
            int nb = 0;
            const uint8_t* blob = st.col_blob(1, nb);
            r.blob = rb_arena.push(blob, nb);
            rb_rows.push_back(std::move(r));
        }
        SqliteStmt st2(conn, "SELECT fid, geom, from_lane_group_fid, to_lane_group_fid FROM lane_group_connectors");
        while (st2.step_row()) {
            RbcRow r{};
            r.fid = st2.col_i64(0);
            int nb = 0;
            const uint8_t* blob = st2.col_blob(1, nb);
            r.blob = rbc_arena.push(blob, nb);
            r.from_lg = st2.is_null(2) ? -1 : st2.col_i64(2);
            r.to_lg = st2.is_null(3) ? -1 : st2.col_i64(3);
            rbc_rows.push_back(std::move(r));
        }
    }
    {
        bl_arena.data.reserve(12 * 1024 * 1024);
        SqliteStmt st(conn, "SELECT lane_fid, lane_connector_fid, geom FROM baseline_paths");
        while (st.step_row()) {
            BlRow r{};
            r.has_lane = !st.is_null(0);
            r.lane_fid = r.has_lane ? st.col_i64(0) : -1;
            r.has_lc = !st.is_null(1);
            r.lc_fid = r.has_lc ? st.col_i64(1) : -1;
            int nb = 0;
            const uint8_t* blob = st.col_blob(2, nb);
            r.blob = bl_arena.push(blob, nb);
            bl_rows.push_back(std::move(r));
        }
    }
    {
        // Zero-copy: boundaries is up to 17MB, and we only need the 2 endpoints per linestring!
        SqliteStmt st(conn, "SELECT fid, geom FROM boundaries");
        while (st.step_row()) {
            BndRow r{};
            r.fid = st.col_i64(0);
            int nb = 0;
            const uint8_t* blob = st.col_blob(1, nb);
            r.valid = parse_wkb_linestring_endpoints(blob, nb, proj, r.p0, r.p1);
            if (r.valid) bnd_rows.push_back(r);
        }
    }
    {
        SqliteStmt st(conn, "SELECT fid, geom FROM stop_polygons");
        while (st.step_row()) {
            NativeStopLine s{};
            s.fid = st.col_i64(0);
            int nb = 0;
            const uint8_t* blob = st.col_blob(1, nb);
            parse_wkb_single_polygon(blob, nb, proj, s.polygon);
            stop_rows.push_back(std::move(s));
        }
        SqliteStmt st2(conn, "SELECT geom FROM intersections");
        while (st2.step_row()) {
            int nb = 0;
            const uint8_t* blob = st2.col_blob(0, nb);
            parse_wkb_polygons(blob, nb, proj, inter_rows);
        }
        SqliteStmt st3(conn, "SELECT geom FROM carpark_areas");
        while (st3.step_row()) {
            int nb = 0;
            const uint8_t* blob = st3.col_blob(0, nb);
            parse_wkb_polygons(blob, nb, proj, carpark_rows);
        }
        SqliteStmt st4(conn, "SELECT geom FROM generic_drivable_areas");
        while (st4.step_row()) {
            int nb = 0;
            const uint8_t* blob = st4.col_blob(0, nb);
            parse_wkb_polygons(blob, nb, proj, gen_driv_rows);
        }
        SqliteStmt st5(conn, "SELECT geom FROM road_segments");
        while (st5.step_row()) {
            int nb = 0;
            const uint8_t* blob = st5.col_blob(0, nb);
            parse_wkb_polygons(blob, nb, proj, road_seg_rows);
        }
    }

    // Parallel WKB decode + Kruger UTM projection + Polygon/Polyline finalize across ALL threads!
    {
        const size_t n_lane = lane_rows.size();
        const size_t n_lcp = lc_poly_rows.size();
        const size_t n_rb = rb_rows.size();
        const size_t n_rbc = rbc_rows.size();
        const size_t n_bl = bl_rows.size();
        const size_t total_items = n_lane + n_lcp + n_rb + n_rbc + n_bl;
        const int n_par = std::min<int>(std::max(1, num_threads), 32);
        auto decode_range = [&](size_t lo, size_t hi) {
            for (size_t idx = lo; idx < hi; ++idx) {
                if (idx < n_lane) {
                    auto& r = lane_rows[idx];
                    if (r.blob.len > 0) parse_wkb_single_polygon(lane_arena.data.data() + r.blob.off, r.blob.len, proj, r.poly);
                } else if (idx < n_lane + n_lcp) {
                    auto& r = lc_poly_rows[idx - n_lane];
                    if (r.blob.len > 0) parse_wkb_single_polygon(lc_poly_arena.data.data() + r.blob.off, r.blob.len, proj, r.poly);
                } else if (idx < n_lane + n_lcp + n_rb) {
                    auto& r = rb_rows[idx - n_lane - n_lcp];
                    if (r.blob.len > 0) parse_wkb_single_polygon(rb_arena.data.data() + r.blob.off, r.blob.len, proj, r.poly);
                } else if (idx < n_lane + n_lcp + n_rb + n_rbc) {
                    auto& r = rbc_rows[idx - n_lane - n_lcp - n_rb];
                    if (r.blob.len > 0) parse_wkb_single_polygon(rbc_arena.data.data() + r.blob.off, r.blob.len, proj, r.poly);
                } else {
                    auto& r = bl_rows[idx - n_lane - n_lcp - n_rb - n_rbc];
                    if (r.blob.len > 0) {
                        parse_wkb_linestring(bl_arena.data.data() + r.blob.off, r.blob.len, proj, r.poly.pts);
                        r.poly.finalize();
                    }
                }
            }
        };
        if (n_par > 1 && total_items > 128) {
            std::vector<std::thread> dths;
            dths.reserve(static_cast<size_t>(n_par));
            // Stride chunks of 64 items for balanced load between small lanes and large lane connectors
            std::atomic<size_t> next_item{0};
            constexpr size_t kChunk = 64;
            for (int t = 0; t < n_par; ++t) {
                dths.emplace_back([&]() {
                    while (true) {
                        const size_t lo = next_item.fetch_add(kChunk, std::memory_order_relaxed);
                        if (lo >= total_items) break;
                        decode_range(lo, std::min(lo + kChunk, total_items));
                    }
                });
            }
            for (auto& th : dths) th.join();
        } else {
            decode_range(0, total_items);
        }
    }

    auto m = std::make_shared<NativeMap>();
    m->gpkg_path = gpkg_path;
    m->num_lanes = static_cast<int32_t>(lane_rows.size());
    m->num_lane_connectors = static_cast<int32_t>(lc_rows.size());
    m->num_roadblocks = static_cast<int32_t>(rb_rows.size());
    m->num_roadblock_connectors = static_cast<int32_t>(rbc_rows.size());
    m->stop_lines = std::move(stop_rows);
    for (int32_t i = 0; i < static_cast<int32_t>(m->stop_lines.size()); ++i) {
        m->stop_fid_to_idx[m->stop_lines[static_cast<size_t>(i)].fid] = i;
    }

    // Build boundary lookup
    std::unordered_map<int64_t, size_t> bnd_map;
    bnd_map.reserve(bnd_rows.size() * 2);
    for (size_t i = 0; i < bnd_rows.size(); ++i) bnd_map[bnd_rows[i].fid] = i;

    // Build roadblocks + roadblock connectors
    m->roadblocks.resize(static_cast<size_t>(m->num_roadblocks + m->num_roadblock_connectors));
    m->rb_fid_to_idx.reserve(rb_rows.size() * 2);
    m->rbc_fid_to_idx.reserve(rbc_rows.size() * 2);
    m->any_rb_fid_to_idx.reserve((rb_rows.size() + rbc_rows.size()) * 2);
    for (int32_t i = 0; i < m->num_roadblocks; ++i) {
        auto& rb = m->roadblocks[static_cast<size_t>(i)];
        rb.fid = rb_rows[static_cast<size_t>(i)].fid;
        rb.id = i;
        rb.is_connector = false;
        rb.polygon = std::move(rb_rows[static_cast<size_t>(i)].poly);
        m->rb_fid_to_idx[rb.fid] = i;
        m->any_rb_fid_to_idx[rb.fid] = i;
    }
    for (int32_t i = 0; i < m->num_roadblock_connectors; ++i) {
        const int32_t rb_idx = m->num_roadblocks + i;
        auto& rbc = m->roadblocks[static_cast<size_t>(rb_idx)];
        rbc.fid = rbc_rows[static_cast<size_t>(i)].fid;
        rbc.id = rb_idx;
        rbc.is_connector = true;
        rbc.polygon = std::move(rbc_rows[static_cast<size_t>(i)].poly);
        m->rbc_fid_to_idx[rbc.fid] = rb_idx;
        m->any_rb_fid_to_idx[rbc.fid] = rb_idx;
    }
    // Wire roadblock <-> roadblock connector edges (exact DB row order!)
    for (int32_t i = 0; i < m->num_roadblock_connectors; ++i) {
        const int32_t rbc_idx = m->num_roadblocks + i;
        auto it_from = m->rb_fid_to_idx.find(rbc_rows[static_cast<size_t>(i)].from_lg);
        auto it_to = m->rb_fid_to_idx.find(rbc_rows[static_cast<size_t>(i)].to_lg);
        if (it_from != m->rb_fid_to_idx.end()) {
            m->roadblocks[static_cast<size_t>(rbc_idx)].incoming.push_back(it_from->second);
            m->roadblocks[static_cast<size_t>(it_from->second)].outgoing.push_back(rbc_idx);
        }
        if (it_to != m->rb_fid_to_idx.end()) {
            m->roadblocks[static_cast<size_t>(rbc_idx)].outgoing.push_back(it_to->second);
            m->roadblocks[static_cast<size_t>(it_to->second)].incoming.push_back(rbc_idx);
        }
    }

    // Build edges (lanes + lane connectors)
    m->edges.resize(static_cast<size_t>(m->num_lanes + m->num_lane_connectors));
    m->lane_fid_to_idx.reserve(lane_rows.size() * 2);
    m->lc_fid_to_idx.reserve(lc_rows.size() * 2);
    for (int32_t i = 0; i < m->num_lanes; ++i) {
        const auto& lr = lane_rows[static_cast<size_t>(i)];
        auto& e = m->edges[static_cast<size_t>(i)];
        e.fid = lr.fid;
        e.id = i;
        e.is_lane = true;
        e.lane_index = lr.lane_index;
        e.speed_limit_mps = lr.speed_limit;
        e.has_speed_limit = lr.has_speed;
        e.polygon = std::move(lane_rows[static_cast<size_t>(i)].poly);
        auto it_rb = m->rb_fid_to_idx.find(lr.lane_group_fid);
        if (it_rb != m->rb_fid_to_idx.end()) {
            e.parent_rb = it_rb->second;
            m->roadblocks[static_cast<size_t>(it_rb->second)].interior_edges.push_back(i);
        }
        if (auto it = bnd_map.find(lr.left_bnd); it != bnd_map.end()) {
            e.left_bnd_start = bnd_rows[it->second].p0;
            e.left_bnd_end = bnd_rows[it->second].p1;
            e.has_left_bnd = true;
        }
        if (auto it = bnd_map.find(lr.right_bnd); it != bnd_map.end()) {
            e.right_bnd_start = bnd_rows[it->second].p0;
            e.right_bnd_end = bnd_rows[it->second].p1;
            e.has_right_bnd = true;
        }
        m->lane_fid_to_idx[e.fid] = i;
    }

    // Build sorted interior_edges and adjacent_edges for roadblocks (lanes numbered 1..K left to right)
    for (int32_t rbi = 0; rbi < m->num_roadblocks; ++rbi) {
        auto& rb = m->roadblocks[static_cast<size_t>(rbi)];
        rb.interior_edges_sorted = rb.interior_edges;
        std::stable_sort(rb.interior_edges_sorted.begin(), rb.interior_edges_sorted.end(), [&](int32_t a, int32_t b) {
            return m->edges[static_cast<size_t>(a)].lane_index < m->edges[static_cast<size_t>(b)].lane_index;
        });
        for (int32_t ei : rb.interior_edges) {
            const int32_t li = m->edges[static_cast<size_t>(ei)].lane_index;
            for (int32_t ej : rb.interior_edges) {
                const int32_t lj = m->edges[static_cast<size_t>(ej)].lane_index;
                if (lj == li - 1) m->edges[static_cast<size_t>(ei)].adj_left = ej;
                else if (lj == li + 1) m->edges[static_cast<size_t>(ei)].adj_right = ej;
            }
        }
    }

    // Lane connector polygons lookup (preserve gen_lane_connectors_scaled_width_polygons row order for lc_grid!)
    std::unordered_map<int64_t, size_t> lc_poly_map;
    lc_poly_map.reserve(lc_poly_rows.size() * 2);
    for (size_t i = 0; i < lc_poly_rows.size(); ++i) lc_poly_map[lc_poly_rows[i].lc_fid] = i;
    std::vector<size_t> lc_poly_rank(static_cast<size_t>(m->num_lane_connectors), lc_poly_rows.size());

    for (int32_t i = 0; i < m->num_lane_connectors; ++i) {
        const auto& lcr = lc_rows[static_cast<size_t>(i)];
        const int32_t eidx = m->num_lanes + i;
        auto& e = m->edges[static_cast<size_t>(eidx)];
        e.fid = lcr.fid;
        e.id = eidx;
        e.is_lane = false;
        e.speed_limit_mps = lcr.speed_limit;
        e.has_speed_limit = lcr.has_speed;
        e.has_traffic_lights = !lcr.tl_stop_fids.empty();
        if (auto it = m->rbc_fid_to_idx.find(lcr.rbc_fid); it != m->rbc_fid_to_idx.end()) {
            e.parent_rb = it->second;
            m->roadblocks[static_cast<size_t>(it->second)].interior_edges.push_back(eidx);
            m->roadblocks[static_cast<size_t>(it->second)].interior_edges_sorted.push_back(eidx);
        }
        // exit_lane_fid = incoming lane to LC; entry_lane_fid = outgoing lane from LC!
        if (auto it = m->lane_fid_to_idx.find(lcr.exit_lane); it != m->lane_fid_to_idx.end()) {
            e.incoming.push_back(it->second);
            m->edges[static_cast<size_t>(it->second)].outgoing.push_back(eidx);
        }
        if (auto it = m->lane_fid_to_idx.find(lcr.entry_lane); it != m->lane_fid_to_idx.end()) {
            e.outgoing.push_back(it->second);
            m->edges[static_cast<size_t>(it->second)].incoming.push_back(eidx);
        }
        if (auto it = lc_poly_map.find(lcr.fid); it != lc_poly_map.end()) {
            lc_poly_rank[static_cast<size_t>(i)] = it->second;
            auto& lpr = lc_poly_rows[it->second];
            e.polygon = std::move(lpr.poly);
            if (auto ib = bnd_map.find(lpr.left_bnd); ib != bnd_map.end()) {
                e.left_bnd_start = bnd_rows[ib->second].p0;
                e.left_bnd_end = bnd_rows[ib->second].p1;
                e.has_left_bnd = true;
            }
            if (auto ib = bnd_map.find(lpr.right_bnd); ib != bnd_map.end()) {
                e.right_bnd_start = bnd_rows[ib->second].p0;
                e.right_bnd_end = bnd_rows[ib->second].p1;
                e.has_right_bnd = true;
            }
        }
        m->lc_fid_to_idx[e.fid] = eidx;
    }

    // Attach already-finalized baselines (decoded & finalized in parallel above)
    for (auto& br : bl_rows) {
        if (br.has_lane) {
            if (auto it = m->lane_fid_to_idx.find(br.lane_fid); it != m->lane_fid_to_idx.end()) {
                m->edges[static_cast<size_t>(it->second)].baseline = std::move(br.poly);
            }
        } else if (br.has_lc) {
            if (auto it = m->lc_fid_to_idx.find(br.lc_fid); it != m->lc_fid_to_idx.end()) {
                m->edges[static_cast<size_t>(it->second)].baseline = std::move(br.poly);
            }
        }
    }

    // Assemble intersections & drivable_areas (road_segments + intersections + generic_drivable_areas + carpark_areas)
    m->intersections = std::move(inter_rows);
    m->drivable_areas.reserve(road_seg_rows.size() + m->intersections.size() + gen_driv_rows.size() + carpark_rows.size());
    for (auto& p : road_seg_rows) m->drivable_areas.push_back(std::move(p));
    for (const auto& p : m->intersections) m->drivable_areas.push_back(p);
    for (auto& p : gen_driv_rows) m->drivable_areas.push_back(std::move(p));
    for (auto& p : carpark_rows) m->drivable_areas.push_back(std::move(p));

    // Wire stop_lines onto lane connectors AND build all 6 spatial grids in parallel!
    auto wire_stop_lines = [&]() {
        for (int32_t i = 0; i < m->num_lane_connectors; ++i) {
            const auto& lcr = lc_rows[static_cast<size_t>(i)];
            if (lcr.tl_stop_fids.empty()) continue;
            const int32_t eidx = m->num_lanes + i;
            auto& e = m->edges[static_cast<size_t>(eidx)];
            auto sfids = parse_csv_i64(lcr.tl_stop_fids);
            std::vector<int32_t> cands;
            for (int64_t sf : sfids) {
                if (auto it = m->stop_fid_to_idx.find(sf); it != m->stop_fid_to_idx.end()) {
                    cands.push_back(it->second);
                }
            }
            if (cands.empty()) continue;
            for (int32_t si : cands) {
                if (m->stop_lines[static_cast<size_t>(si)].polygon.intersects_polyline(e.baseline.pts)) {
                    e.stop_lines.push_back(si);
                }
            }
            if (e.stop_lines.empty() && !e.baseline.pts.empty()) {
                const Vec2 start = e.baseline.pts[0];
                int32_t best_si = cands[0];
                double best_d = std::numeric_limits<double>::infinity();
                for (int32_t si : cands) {
                    const double d = m->stop_lines[static_cast<size_t>(si)].polygon.distance_to_point(start.x, start.y);
                    if (d < best_d) { best_d = d; best_si = si; }
                }
                e.stop_lines.push_back(best_si);
            }
        }
    };
    auto build_lane_grid = [&]() {
        std::vector<AABB> boxes(static_cast<size_t>(m->num_lanes));
        for (int32_t i = 0; i < m->num_lanes; ++i) boxes[static_cast<size_t>(i)] = m->edges[static_cast<size_t>(i)].polygon.aabb;
        m->lane_grid.build(boxes, 20.0);
    };
    auto build_lc_grid = [&]() {
        std::vector<AABB> boxes(static_cast<size_t>(m->num_lane_connectors));
        for (int32_t i = 0; i < m->num_lane_connectors; ++i) {
            boxes[static_cast<size_t>(i)] = m->edges[static_cast<size_t>(m->num_lanes + i)].polygon.aabb;
        }
        m->lc_grid.build(boxes, 20.0);
        // Match exact NuPlanMap LANE_CONNECTOR GeoDataFrame row order (gen_lane_connectors_scaled_width_polygons)!
        for (size_t c = 0; c + 1 < m->lc_grid.cell_offsets.size(); ++c) {
            const uint32_t b = m->lc_grid.cell_offsets[c];
            const uint32_t e = m->lc_grid.cell_offsets[c + 1];
            if (e - b > 1) {
                std::sort(m->lc_grid.cell_items.begin() + b, m->lc_grid.cell_items.begin() + e,
                          [&](int32_t a, int32_t b_idx) {
                              return lc_poly_rank[static_cast<size_t>(a)] < lc_poly_rank[static_cast<size_t>(b_idx)];
                          });
            }
        }
    };
    auto build_rb_grids = [&]() {
        std::vector<AABB> boxes(static_cast<size_t>(m->num_roadblocks));
        for (int32_t i = 0; i < m->num_roadblocks; ++i) boxes[static_cast<size_t>(i)] = m->roadblocks[static_cast<size_t>(i)].polygon.aabb;
        m->rb_grid.build(boxes, 25.0);

        boxes.resize(static_cast<size_t>(m->num_roadblock_connectors));
        for (int32_t i = 0; i < m->num_roadblock_connectors; ++i) {
            boxes[static_cast<size_t>(i)] = m->roadblocks[static_cast<size_t>(m->num_roadblocks + i)].polygon.aabb;
        }
        m->rbc_grid.build(boxes, 25.0);
    };
    auto build_driv_grids = [&]() {
        std::vector<AABB> boxes(m->intersections.size());
        for (size_t i = 0; i < m->intersections.size(); ++i) boxes[i] = m->intersections[i].aabb;
        m->intersection_grid.build(boxes, 25.0);

        boxes.resize(m->drivable_areas.size());
        for (size_t i = 0; i < m->drivable_areas.size(); ++i) boxes[i] = m->drivable_areas[i].aabb;
        m->drivable_grid.build(boxes, 25.0);
    };

    if (num_threads >= 4) {
        std::thread tg1(wire_stop_lines);
        std::thread tg2(build_lane_grid);
        std::thread tg3(build_lc_grid);
        std::thread tg4(build_rb_grids);
        build_driv_grids();
        tg1.join(); tg2.join(); tg3.join(); tg4.join();
    } else {
        wire_stop_lines();
        build_lane_grid();
        build_lc_grid();
        build_rb_grids();
        build_driv_grids();
    }

    {
        std::lock_guard<std::mutex> lk(g_map_cache_mu);
        if (g_map_cache.size() >= 8) g_map_cache.clear();
        g_map_cache[ckey] = m;
    }
    return m;
}

}  // namespace interplan_fast
