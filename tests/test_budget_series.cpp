// Budget time series of the boot report (guest/budget_series.h, #2419).

#include <cstdio>
#include <string>

#include "guest/budget_series.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_budget_series.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl((expr), #expr, __LINE__)

using playgta6::guest::BudgetSeries;
using playgta6::guest::BudgetSeriesSample;

}  // namespace

int main() {
    BudgetSeries series;
    CHECK(series.json() == "null");

    BudgetSeriesSample s;
    s.t_ms = 1000;
    s.tex_used = 100;
    s.tex_budget = 800;
    s.tex_pending = 7;
    s.pinned = 10;
    s.non_evictable = 20;
    s.evictable = 30;
    s.buffers = 40;
    s.dawn_allocated = 500;
    s.dawn_used = 450;
    s.gpu_local = 600;
    s.lru_evictions = 5;
    s.lru_rematerialized = 3;
    series.observe(s);
    s.t_ms = 2000;
    s.lru_evictions = 9;
    s.lru_rematerialized = 4;
    series.observe(s);
    s.t_ms = 3000;
    s.lru_evictions = 9;  // no eviction in this interval
    series.observe(s);
    s.t_ms = 4000;
    s.lru_evictions = 2;  // counter reset (a new run): never a huge wrapped delta
    s.lru_rematerialized = 1;
    series.observe(s);

    const std::string j = series.json();
    CHECK(j.find("\"columns\": [\"t_ms\", \"tex_used\"") != std::string::npos);
    CHECK(j.find("[1000, 100, 800, 7, 10, 20, 30, 40, 500, 450, 600, 5, 3]") != std::string::npos);
    CHECK(j.find("[2000, 100, 800, 7, 10, 20, 30, 40, 500, 450, 600, 4, 1]") != std::string::npos);
    CHECK(j.find("[3000, 100, 800, 7, 10, 20, 30, 40, 500, 450, 600, 0, 0]") != std::string::npos);
    CHECK(j.find("[4000, 100, 800, 7, 10, 20, 30, 40, 500, 450, 600, 0, 0]") != std::string::npos);
    CHECK(j.find("\"dropped\": 0") != std::string::npos);

    series.reset();
    CHECK(series.rows() == 0);
    for (size_t i = 0; i < playgta6::guest::kBudgetSeriesMaxRows + 3; ++i) {
        series.observe(s);
    }
    CHECK(series.rows() == playgta6::guest::kBudgetSeriesMaxRows);
    CHECK(series.json().find("\"dropped\": 3") != std::string::npos);

    if (g_failures == 0) {
        std::printf("test_budget_series: all checks passed\n");
        return 0;
    }
    return 1;
}
