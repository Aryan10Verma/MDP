// PDE LAB — Laplace / Poisson solver (deal.II reference implementation of the .prm contract)
//
//   -div(k(x,y) grad u) = f(x,y)   in a rectangle
//   u = g on Dirichlet sides,  k du/dn = q on Neumann sides
//
// Usage: laplace_solver parameters.prm      (run inside the run directory)

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_refinement.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/sparsity_pattern.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/error_estimator.h>
#include <deal.II/numerics/vector_tools.h>

#include <filesystem>
#include <map>

#include "../common/prm_contract.h"

using namespace dealii;
using namespace pdelab;

class LaplaceSolver
{
public:
  explicit LaplaceSolver(const std::string &prm_file);
  int run();

private:
  void declare();
  void setup();
  void assemble();
  SolveInfo solve_system();
  void write_output(const SolveInfo &info, double runtime);

  ParameterHandler prm;
  LinearSolverSettings ls;
  Triangulation<2> tria;
  std::unique_ptr<FE_Q<2>> fe;
  DoFHandler<2> dof_handler;
  AffineConstraints<double> constraints;
  SparsityPattern sparsity;
  SparseMatrix<double> A;
  Vector<double> u, rhs;

  Functions::ParsedFunction<2> coefficient, source;
  std::array<Functions::ParsedFunction<2>, 4> bc_value;
  std::array<std::string, 4> bc_type;
  std::string out_dir, base, diag_file, model;
};

LaplaceSolver::LaplaceSolver(const std::string &prm_file)
  : dof_handler(tria)
{
  declare();
  prm.parse_input(prm_file);
  ls.parse(prm);
  prm.enter_subsection("Laplace");
  model = prm.get("Physical model");
  parse_function(prm, "Coefficient", coefficient);
  parse_function(prm, "Source", source);
  prm.enter_subsection("Boundary conditions");
  for (unsigned int i = 0; i < 4; ++i)
    {
      prm.enter_subsection(side_names[i]);
      AssertThrow(prm.get_integer("Boundary id") == static_cast<long>(i), ExcMessage("unexpected boundary id"));
      bc_type[i] = prm.get("Type");
      parse_function(prm, "Value", bc_value[i]);
      prm.leave_subsection();
    }
  prm.leave_subsection();
  prm.leave_subsection();
  prm.enter_subsection("Output");
  out_dir   = prm.get("Output directory");
  base      = prm.get("Base name");
  diag_file = prm.get("Diagnostics file");
  prm.leave_subsection();
}

void LaplaceSolver::declare()
{
  declare_common(prm);
  prm.enter_subsection("Laplace");
  prm.declare_entry("Problem type", "Poisson", Patterns::Selection("Laplace|Poisson"));
  prm.declare_entry("Physical model", "", Patterns::Anything());
  declare_function(prm, "Coefficient");
  declare_function(prm, "Source");
  prm.enter_subsection("Boundary conditions");
  for (const auto &s : side_names)
    {
      prm.enter_subsection(s);
      prm.declare_entry("Boundary id", "0", Patterns::Integer(0, 3));
      prm.declare_entry("Type", "Dirichlet", Patterns::Selection("Dirichlet|Neumann"));
      declare_function(prm, "Value");
      prm.leave_subsection();
    }
  prm.leave_subsection();
  prm.leave_subsection();
}

void LaplaceSolver::setup()
{
  dof_handler.distribute_dofs(*fe);
  u.reinit(dof_handler.n_dofs());
  rhs.reinit(dof_handler.n_dofs());
  constraints.clear();
  DoFTools::make_hanging_node_constraints(dof_handler, constraints);
  for (unsigned int i = 0; i < 4; ++i)
    if (bc_type[i] == "Dirichlet")
      VectorTools::interpolate_boundary_values(dof_handler, i, bc_value[i], constraints);
  constraints.close();
  DynamicSparsityPattern dsp(dof_handler.n_dofs());
  DoFTools::make_sparsity_pattern(dof_handler, dsp, constraints, false);
  sparsity.copy_from(dsp);
  A.reinit(sparsity);
}

void LaplaceSolver::assemble()
{
  const QGauss<2> quad(fe->degree + 1);
  const QGauss<1> face_quad(fe->degree + 1);
  FEValues<2> fv(*fe, quad, update_values | update_gradients | update_quadrature_points | update_JxW_values);
  FEFaceValues<2> ffv(*fe, face_quad, update_values | update_quadrature_points | update_JxW_values);
  const unsigned int n = fe->n_dofs_per_cell();
  FullMatrix<double> cell_A(n, n);
  Vector<double> cell_b(n);
  std::vector<types::global_dof_index> dofs(n);
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      fv.reinit(cell);
      cell_A = 0;
      cell_b = 0;
      for (const unsigned int q : fv.quadrature_point_indices())
        {
          const auto &x = fv.quadrature_point(q);
          const double k = coefficient.value(x), f = source.value(x);
          for (const unsigned int i : fv.dof_indices())
            {
              for (const unsigned int j : fv.dof_indices())
                cell_A(i, j) += k * fv.shape_grad(i, q) * fv.shape_grad(j, q) * fv.JxW(q);
              cell_b(i) += f * fv.shape_value(i, q) * fv.JxW(q);
            }
        }
      for (const auto &face : cell->face_iterators())
        if (face->at_boundary() && bc_type[face->boundary_id()] == "Neumann")
          {
            ffv.reinit(cell, face);
            for (const unsigned int q : ffv.quadrature_point_indices())
              {
                const double g = bc_value[face->boundary_id()].value(ffv.quadrature_point(q));
                for (const unsigned int i : ffv.dof_indices())
                  cell_b(i) += g * ffv.shape_value(i, q) * ffv.JxW(q);
              }
          }
      cell->get_dof_indices(dofs);
      constraints.distribute_local_to_global(cell_A, cell_b, dofs, A, rhs);
    }
}

SolveInfo LaplaceSolver::solve_system()
{
  const SolveInfo info = solve(ls, A, u, rhs);
  constraints.distribute(u);
  return info;
}

void LaplaceSolver::write_output(const SolveInfo &info, const double runtime)
{
  std::filesystem::create_directories(out_dir);
  DataOut<2> data_out;
  data_out.attach_dof_handler(dof_handler);
  data_out.add_data_vector(u, "u");
  data_out.build_patches(fe->degree);
  std::ofstream f(out_dir + "/" + base + ".vtu");
  data_out.write_vtu(f);

  // statistics: nodal min/max, area-weighted mean
  const QGauss<2> quad(fe->degree + 1);
  FEValues<2> fv(*fe, quad, update_values | update_JxW_values);
  std::vector<double> vals(quad.size());
  double integral = 0, area = 0;
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      fv.reinit(cell);
      fv.get_function_values(u, vals);
      for (const unsigned int q : fv.quadrature_point_indices())
        {
          integral += vals[q] * fv.JxW(q);
          area += fv.JxW(q);
        }
    }
  const std::string unit = model == "Electrostatic potential" ? "V" : (model == "Steady heat conduction" ? "K" : "1");
  Json lsj, stats, j;
  lsj.str("type", ls.solver).str("preconditioner", ls.preconditioner).integer("iterations", info.iterations)
    .num("relative_residual", info.relative_residual);
  stats.num("min", *std::min_element(u.begin(), u.end())).num("max", *std::max_element(u.begin(), u.end()))
    .num("mean", integral / area);
  j.str("backend", "dealii")
    .str("solver", "laplace")
    .str("method", "FE_Q(" + std::to_string(fe->degree) + ") continuous Galerkin, deal.II " DEAL_II_PACKAGE_VERSION)
    .boolean("converged", true)
    .integer("n_cells", tria.n_active_cells())
    .integer("n_dofs", dof_handler.n_dofs())
    .raw("linear_solver", lsj.dump())
    .raw("fields", "[{\"name\": \"u\", \"type\": \"scalar\", \"unit\": \"" + unit + "\"}]")
    .raw("statistics", stats.dump())
    .raw("outputs", "[\"" + out_dir + "/" + base + ".vtu\"]")
    .num("runtime_s", runtime);
  j.write(diag_file);
}

int LaplaceSolver::run()
{
  Timer timer;
  prm.enter_subsection("Geometry");
  const Point<2> p1(prm.get_double("Origin x"), prm.get_double("Origin y"));
  const Point<2> p2(p1[0] + prm.get_double("Width"), p1[1] + prm.get_double("Height"));
  prm.leave_subsection();
  prm.enter_subsection("Mesh");
  const std::vector<unsigned int> reps = {static_cast<unsigned int>(prm.get_integer("Subdivisions x")),
                                          static_cast<unsigned int>(prm.get_integer("Subdivisions y"))};
  const unsigned int global = prm.get_integer("Global refinement");
  const bool adaptive = prm.get_bool("Adaptive refinement");
  const unsigned int max_level = prm.get_integer("Maximum refinement level");
  fe = std::make_unique<FE_Q<2>>(prm.get_integer("Finite element degree"));
  prm.leave_subsection();

  GridGenerator::subdivided_hyper_rectangle(tria, reps, p1, p2, /*colorize=*/true);
  tria.refine_global(global);
  std::cout << "PDE LAB deal.II Laplace solver (deal.II " << DEAL_II_PACKAGE_VERSION << ")" << std::endl;

  const unsigned int cycles = adaptive && max_level > global ? max_level - global + 1 : 1;
  SolveInfo info;
  try
    {
      for (unsigned int c = 0; c < cycles; ++c)
        {
          if (c > 0)
            {
              Vector<float> err(tria.n_active_cells());
              KellyErrorEstimator<2>::estimate(dof_handler, QGauss<1>(fe->degree + 1), {}, u, err);
              GridRefinement::refine_and_coarsen_fixed_number(tria, err, 0.3, 0.03);
              if (tria.n_levels() > max_level)
                for (const auto &cell : tria.active_cell_iterators_on_level(max_level))
                  cell->clear_refine_flag();
              tria.execute_coarsening_and_refinement();
            }
          setup();
          assemble();
          std::cout << "Cycle " << c << ": " << tria.n_active_cells() << " cells, " << dof_handler.n_dofs()
                    << " dofs" << std::endl;
          info = solve_system();
          std::cout << ls.solver << " (" << ls.preconditioner << "): " << info.iterations
                    << " iterations, relative residual " << info.relative_residual << std::endl;
          progress(double(c + 1) / cycles * 0.95);
        }
    }
  catch (const SolverControl::NoConvergence &e)
    {
      std::ostringstream msg;
      msg << ls.solver << " did not converge in " << e.last_step << " iterations (residual " << e.last_residual
          << "). Increase the iteration limit, loosen the tolerance, or use a stronger preconditioner.";
      std::cout << "ERROR: " << msg.str() << std::endl;
      Json j;
      j.str("backend", "dealii").str("solver", "laplace").boolean("converged", false).str("error", msg.str());
      j.write(diag_file);
      return 4;
    }
  write_output(info, timer.wall_time());
  progress(1.0);
  std::cout << "Done." << std::endl;
  return 0;
}

int main(int argc, char **argv)
{
  if (argc < 2)
    {
      std::cerr << "usage: laplace_solver parameters.prm" << std::endl;
      return 2;
    }
  try
    {
      LaplaceSolver solver(argv[1]);
      return solver.run();
    }
  catch (const std::exception &e)
    {
      std::cerr << "ERROR: " << e.what() << std::endl;
      return 1;
    }
}
