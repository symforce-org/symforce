/* ----------------------------------------------------------------------------
 * SymForce - Copyright 2025, Skydio, Inc.
 * This source code is under the Apache 2.0 license found in the LICENSE file.
 * ---------------------------------------------------------------------------- */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cuda_runtime.h>

#include "solver.h"

namespace {

constexpr size_t kNumNodes = 4096;

bool HaveDevice() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

struct Solve {
  caspar::SolveResult result;
  std::vector<double> x;
};

// Independent Rosenbrock problems, all started at (-1.2, 1).
caspar::GraphSolver MakeRosenbrockSolver(const caspar::SolverParams<double>& params) {
  caspar::GraphSolver solver(params, kNumNodes, kNumNodes);

  std::vector<unsigned int> indices(kNumNodes);
  std::vector<double> x(2 * kNumNodes);
  for (size_t i = 0; i < kNumNodes; i++) {
    indices[i] = static_cast<unsigned int>(i);
    x[2 * i + 0] = -1.2;
    x[2 * i + 1] = 1.0;
  }

  solver.SetRosenbrockXIndicesFromHost(indices.data(), kNumNodes);
  solver.SetMatrix21NodesFromStackedHost(x.data(), 0, kNumNodes);
  solver.finish_indices();
  return solver;
}

Solve RunOn(caspar::GraphSolver& solver) {
  Solve solve;
  solve.result = solver.solve(/* print_progress */ false, /* verbose_logging */ true);
  solve.x.resize(2 * kNumNodes);
  solver.GetMatrix21NodesToStackedHost(solve.x.data(), 0, kNumNodes);
  return solve;
}

Solve Run(const caspar::SolverParams<double>& params) {
  caspar::GraphSolver solver = MakeRosenbrockSolver(params);
  return RunOn(solver);
}

// Half the sum of squared residuals, which is what the solver reports.
double ScoreOf(const std::vector<double>& x) {
  double score = 0.0;
  for (size_t i = 0; i < kNumNodes; i++) {
    const double r0 = 10.0 * (x[2 * i + 1] - x[2 * i + 0] * x[2 * i + 0]);
    const double r1 = 1.0 - x[2 * i + 0];
    score += r0 * r0 + r1 * r1;
  }
  return 0.5 * score;
}

caspar::SolverParams<double> ParamsWithIterations(const int solver_iter_max) {
  caspar::SolverParams<double> params;
  params.solver_iter_max = solver_iter_max;
  return params;
}

}  // namespace

TEST_CASE("Solver drives a bank of Rosenbrock problems toward the optimum",
          "[caspar_solver_cuda_test]") {
  REQUIRE(HaveDevice());

  const Solve solve = Run(ParamsWithIterations(50));

  CHECK(std::isfinite(solve.result.final_score));
  CHECK(solve.result.final_score < solve.result.initial_score);
  CHECK(solve.x[0] > -1.2);
  CHECK(ScoreOf(solve.x) == Catch::Approx(solve.result.final_score).epsilon(1e-9));
}

TEST_CASE("The last iteration makes progress", "[caspar_solver_cuda_test]") {
  REQUIRE(HaveDevice());

  const Solve one = Run(ParamsWithIterations(1));
  const Solve two = Run(ParamsWithIterations(2));

  CHECK(std::isfinite(two.result.final_score));
  CHECK(two.result.final_score < one.result.final_score);
}

TEST_CASE("step_accepted marks exactly the iterations that moved the score",
          "[caspar_solver_cuda_test]") {
  REQUIRE(HaveDevice());

  const Solve solve = Run(ParamsWithIterations(8));
  REQUIRE(solve.result.iterations.size() > 1);

  int accepted = 0;
  double previous_best = solve.result.initial_score;
  for (const caspar::IterationData& iteration : solve.result.iterations) {
    CAPTURE(iteration.solver_iter, iteration.score_best, previous_best);
    CHECK(iteration.step_accepted == (iteration.score_best < previous_best));
    accepted += iteration.step_accepted;
    previous_best = iteration.score_best;
  }
  CHECK(accepted > 0);
}

TEST_CASE("A solve that accepts non-monotonically still returns what it reports",
          "[caspar_solver_cuda_test]") {
  REQUIRE(HaveDevice());

  caspar::SolverParams<double> params = ParamsWithIterations(8);
  params.pcg_rel_decrease_min = 0.5;
  params.solver_rel_decrease_min = 1.5;

  const Solve solve = Run(params);

  CHECK(std::isfinite(solve.result.final_score));
  CHECK(ScoreOf(solve.x) == Catch::Approx(solve.result.final_score).epsilon(1e-9));
}

TEST_CASE("A solver with no inner iterations is rejected", "[caspar_solver_cuda_test]") {
  REQUIRE(HaveDevice());

  caspar::SolverParams<double> params = ParamsWithIterations(8);
  params.pcg_iter_max = 0;

  CHECK_THROWS(caspar::GraphSolver(params, kNumNodes, kNumNodes));
}

TEST_CASE("GraphSolver can be move-constructed and move-assigned without double-freeing",
          "[caspar_solver_cuda_test]") {
  REQUIRE(HaveDevice());
  REQUIRE(cudaGetLastError() == cudaSuccess);

  const caspar::SolverParams<double> params = ParamsWithIterations(10);
  const Solve baseline = Run(params);

  const auto check_matches_baseline = [&](const Solve& solve) {
    CHECK(solve.result.final_score == Catch::Approx(baseline.result.final_score).epsilon(1e-9));
    CHECK(ScoreOf(solve.x) == Catch::Approx(solve.result.final_score).epsilon(1e-9));
    REQUIRE(solve.x.size() == baseline.x.size());
    double max_diff = 0.0;
    for (size_t i = 0; i < solve.x.size(); i++) {
      max_diff = std::max(max_diff, std::abs(solve.x[i] - baseline.x[i]));
    }
    CHECK(max_diff < 1e-9);
  };

  {
    std::optional<caspar::GraphSolver> moved;
    {
      caspar::GraphSolver source = MakeRosenbrockSolver(params);
      moved.emplace(std::move(source));
    }  // Destroy moved-from source before solving to catch premature frees.
    check_matches_baseline(RunOn(*moved));
  }
  CHECK(cudaGetLastError() == cudaSuccess);

  {
    caspar::GraphSolver target(params, kNumNodes / 2, kNumNodes / 2);
    {
      caspar::GraphSolver source = MakeRosenbrockSolver(params);
      target = std::move(source);
    }  // Destroy moved-from source before solving to catch premature frees.
    check_matches_baseline(RunOn(target));
  }
  CHECK(cudaGetLastError() == cudaSuccess);

  check_matches_baseline(Run(params));
  CHECK(cudaGetLastError() == cudaSuccess);
}

TEST_CASE("Failed device allocation throws and leaves CUDA usable", "[caspar_solver_cuda_test]") {
  REQUIRE(HaveDevice());

  const caspar::SolverParams<double> params = ParamsWithIterations(10);
  // Hundreds of TB: more than any GPU's memory, yet far below size_t overflow in get_nbytes().
  constexpr size_t kExcessiveNodes = size_t{1} << 40;
  REQUIRE_THROWS_WITH(caspar::GraphSolver(params, kExcessiveNodes, kExcessiveNodes),
                      Catch::Matchers::ContainsSubstring("cudaErrorMemoryAllocation"));
  CHECK(cudaGetLastError() == cudaSuccess);

  const Solve solve = Run(params);
  CHECK(cudaGetLastError() == cudaSuccess);
  CHECK(std::isfinite(solve.result.final_score));
  CHECK(solve.result.final_score < solve.result.initial_score);
  CHECK(ScoreOf(solve.x) == Catch::Approx(solve.result.final_score).epsilon(1e-9));
}

TEST_CASE("Empty problem does not throw or trigger CUDA launch errors",
          "[caspar_solver_cuda_test]") {
  REQUIRE(HaveDevice());
  REQUIRE(cudaGetLastError() == cudaSuccess);

  const caspar::SolverParams<double> params = ParamsWithIterations(5);
  caspar::GraphSolver solver(params, /* Matrix21_num_max */ 0, /* rosenbrock_num_max */ 0);

  REQUIRE_NOTHROW(solver.SetRosenbrockXIndicesFromHost(nullptr, 0));
  CHECK(cudaGetLastError() == cudaSuccess);
  REQUIRE_NOTHROW(solver.SetMatrix21NodesFromStackedHost(nullptr, 0, 0));
  REQUIRE_NOTHROW(solver.finish_indices());

  caspar::SolveResult result;
  REQUIRE_NOTHROW(result = solver.solve(/* print_progress */ false, /* verbose_logging */ true));
  REQUIRE_NOTHROW(solver.GetMatrix21NodesToStackedHost(nullptr, 0, 0));

  CHECK(cudaGetLastError() == cudaSuccess);
  CHECK(result.initial_score == 0.0);
  CHECK(result.final_score == 0.0);
  CHECK(result.exit_reason == caspar::ExitReason::CONVERGED_SCORE_THRESHOLD);
}
