// Zero-link-dependency dynamic SQLite3 C API loader (dlopen libsqlite3.so.0).
#pragma once

#include <cstdint>
#include <mutex>
#include <string>

#ifndef _WIN32
#include <dlfcn.h>
#include <sys/stat.h>
#endif

namespace interplan_fast {

struct sqlite3;
struct sqlite3_stmt;

constexpr int SQLITE_OK_V = 0;
constexpr int SQLITE_ROW_V = 100;
constexpr int SQLITE_DONE_V = 101;
constexpr int SQLITE_NULL_V = 5;
constexpr int SQLITE_OPEN_READONLY_V = 0x00000001;
constexpr int SQLITE_OPEN_URI_V = 0x00000040;
constexpr int SQLITE_OPEN_NOMUTEX_V = 0x00008000;

struct Sqlite3Api {
    bool available{false};
    int (*open_v2)(const char*, sqlite3**, int, const char*){nullptr};
    int (*close_v2)(sqlite3*){nullptr};
    int (*exec)(sqlite3*, const char*, int (*)(void*, int, char**, char**), void*, char**){nullptr};
    int (*prepare_v2)(sqlite3*, const char*, int, sqlite3_stmt**, const char**){nullptr};
    int (*step)(sqlite3_stmt*){nullptr};
    int (*finalize)(sqlite3_stmt*){nullptr};
    int (*reset)(sqlite3_stmt*){nullptr};
    int (*bind_blob)(sqlite3_stmt*, int, const void*, int, void (*)(void*)){nullptr};
    int (*bind_text)(sqlite3_stmt*, int, const char*, int, void (*)(void*)){nullptr};
    int (*bind_int64)(sqlite3_stmt*, int, int64_t){nullptr};
    int (*column_type)(sqlite3_stmt*, int){nullptr};
    int64_t (*column_int64)(sqlite3_stmt*, int){nullptr};
    double (*column_double)(sqlite3_stmt*, int){nullptr};
    const unsigned char* (*column_text)(sqlite3_stmt*, int){nullptr};
    const void* (*column_blob)(sqlite3_stmt*, int){nullptr};
    int (*column_bytes)(sqlite3_stmt*, int){nullptr};
    int (*column_count)(sqlite3_stmt*){nullptr};
    const char* (*errmsg)(sqlite3*){nullptr};
};

inline const Sqlite3Api& get_sqlite3_api() {
    static Sqlite3Api api;
    static std::once_flag once;
    std::call_once(once, []() {
#ifndef _WIN32
        static const char* kCandidates[] = {
            "libsqlite3.so.0",
            "libsqlite3.so",
            "libsqlite3.dylib",
            nullptr,
        };
        void* handle = nullptr;
        for (int i = 0; i < 4; ++i) {
            handle = dlopen(kCandidates[i], RTLD_LAZY | RTLD_LOCAL);
            if (handle) {
                if (dlsym(handle, "sqlite3_open_v2") != nullptr) break;
                if (kCandidates[i] != nullptr) dlclose(handle);
                handle = nullptr;
            }
        }
        if (!handle) return;
        auto load = [&](auto& fn, const char* name) -> bool {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(handle, name));
            return fn != nullptr;
        };
        bool ok = true;
        ok &= load(api.open_v2, "sqlite3_open_v2");
        ok &= load(api.close_v2, "sqlite3_close_v2");
        ok &= load(api.exec, "sqlite3_exec");
        ok &= load(api.prepare_v2, "sqlite3_prepare_v2");
        ok &= load(api.step, "sqlite3_step");
        ok &= load(api.finalize, "sqlite3_finalize");
        ok &= load(api.reset, "sqlite3_reset");
        ok &= load(api.bind_blob, "sqlite3_bind_blob");
        ok &= load(api.bind_text, "sqlite3_bind_text");
        ok &= load(api.bind_int64, "sqlite3_bind_int64");
        ok &= load(api.column_type, "sqlite3_column_type");
        ok &= load(api.column_int64, "sqlite3_column_int64");
        ok &= load(api.column_double, "sqlite3_column_double");
        ok &= load(api.column_text, "sqlite3_column_text");
        ok &= load(api.column_blob, "sqlite3_column_blob");
        ok &= load(api.column_bytes, "sqlite3_column_bytes");
        ok &= load(api.column_count, "sqlite3_column_count");
        ok &= load(api.errmsg, "sqlite3_errmsg");
        api.available = ok;
#endif
    });
    return api;
}

class SqliteReadConn {
public:
    sqlite3* db{nullptr};
    const Sqlite3Api& api;

    static bool file_exists(const std::string& p) noexcept {
#ifndef _WIN32
        struct stat st{};
        return ::stat(p.c_str(), &st) == 0;
#else
        (void)p;
        return false;
#endif
    }

    static std::string make_ro_uri(const std::string& path, bool immutable) {
        std::string uri = "file:";
        uri.reserve(path.size() + 32);
        for (unsigned char c : path) {
            if (c == '%') uri += "%25";
            else if (c == '?') uri += "%3F";
            else if (c == '#') uri += "%23";
            else uri.push_back(static_cast<char>(c));
        }
        uri += immutable ? "?mode=ro&immutable=1" : "?mode=ro";
        return uri;
    }

    explicit SqliteReadConn(const std::string& path) : api(get_sqlite3_api()) {
        if (!api.available) return;
        const bool has_sidecar = file_exists(path + "-wal") || file_exists(path + "-journal");
        const std::string uri = make_ro_uri(path, !has_sidecar);
        const int uri_flags = SQLITE_OPEN_READONLY_V | SQLITE_OPEN_URI_V | SQLITE_OPEN_NOMUTEX_V;
        if (api.open_v2(uri.c_str(), &db, uri_flags, nullptr) != SQLITE_OK_V) {
            if (db) { api.close_v2(db); db = nullptr; }
            const int flags = SQLITE_OPEN_READONLY_V | SQLITE_OPEN_NOMUTEX_V;
            if (api.open_v2(path.c_str(), &db, flags, nullptr) != SQLITE_OK_V) {
                if (db) api.close_v2(db);
                db = nullptr;
                return;
            }
        }
        api.exec(db, "PRAGMA mmap_size=268435456; PRAGMA query_only=ON; PRAGMA temp_store=MEMORY;", nullptr, nullptr, nullptr);
    }

    ~SqliteReadConn() {
        if (db && api.close_v2) {
            api.close_v2(db);
            db = nullptr;
        }
    }

    SqliteReadConn(const SqliteReadConn&) = delete;
    SqliteReadConn& operator=(const SqliteReadConn&) = delete;

    bool ok() const noexcept { return db != nullptr; }
};

class SqliteStmt {
public:
    sqlite3_stmt* stmt{nullptr};
    const Sqlite3Api& api;

    SqliteStmt(const SqliteReadConn& conn, const char* sql) : api(conn.api) {
        if (conn.ok()) {
            if (api.prepare_v2(conn.db, sql, -1, &stmt, nullptr) != SQLITE_OK_V) {
                stmt = nullptr;
            }
        }
    }

    ~SqliteStmt() {
        if (stmt && api.finalize) {
            api.finalize(stmt);
            stmt = nullptr;
        }
    }

    SqliteStmt(const SqliteStmt&) = delete;
    SqliteStmt& operator=(const SqliteStmt&) = delete;

    bool ok() const noexcept { return stmt != nullptr; }
    void reset() const noexcept { if (stmt && api.reset) api.reset(stmt); }
    bool step_row() const noexcept { return stmt && api.step(stmt) == SQLITE_ROW_V; }
    bool is_null(int col) const noexcept { return api.column_type(stmt, col) == SQLITE_NULL_V; }
    int64_t col_i64(int col) const noexcept { return api.column_int64(stmt, col); }
    double col_f64(int col) const noexcept { return api.column_double(stmt, col); }
    std::string col_str(int col) const {
        if (is_null(col)) return {};
        const unsigned char* p = api.column_text(stmt, col);
        const int n = api.column_bytes(stmt, col);
        return (p && n > 0) ? std::string(reinterpret_cast<const char*>(p), static_cast<size_t>(n)) : std::string{};
    }
    const uint8_t* col_blob(int col, int& nbytes) const noexcept {
        if (is_null(col)) {
            nbytes = 0;
            return nullptr;
        }
        nbytes = api.column_bytes(stmt, col);
        return static_cast<const uint8_t*>(api.column_blob(stmt, col));
    }
};

}  // namespace interplan_fast
