// PDE LAB — transient heat solver (deal.II reference implementation of the .prm contract)
//
//   rho c_p dT/dt = div(k grad T) + Q(x,y,t)
//   Dirichlet T = g,  Neumann/Insulated k dT/dn = q,  Robin -k dT/dn = h (T - T_inf)
//   theta-method:  (M + θΔt A) T^{n+1} = (M - (1-θ)Δt A) T^n + Δt [θ F^{n+1} + (1-θ) F^n],  A = K + R
//
// Usage: heat_solver parameters.prm      (run inside the run directory)

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/sparsity_pattern.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

#include <filesystem>
#include <map>

#include "../common/prm_contract.h"

using namespace dealii;
using namespace pdelab;

class HeatSolver
{
public:
  explicit HeatSolver(const std::string &prm_file);
  int run();

private:
  void declare();
  void assemble_matrices();
  void assemble_load(double t, Vector<double> &F);
  void snapshot(unsigned int step, double t);
  void record(unsigned int step, double t);

  ParameterHandler prm;
  LinearSolverSettings ls;
  Triangulation<2> tria;
  std::unique_ptr<FE_Q<2>> fe;
  DoFHandler<2> dof_handler;
  SparsityPattern sparsity;
  SparseMatrix<double> M, A, lhs, rhs_mat, system;
  Vector<double> T;

  double rho, cp, k, t0, t_end, dt, theta;
  unsigned int n_steps, every;
  Functions::ParsedFunction<2> source, initial;
  std::array<Functions::ParsedFunction<2>, 4> bc_value, ambient;
  std::array<std::string, 4> bc_type;
  std::array<double, 4> h_coef{};
  std::string out_dir, base, diag_file;
  std::vector<std::pair<double, std::string>> snapshots;
  std::vector<std::string> history;
};

HeatSolver::HeatSolver(const std::string &prm_file)
  : dof_handler(tria)
{
  declare();
  prm.parse_input(prm_file);
  ls.parse(prm);
  prm.enter_subsection("Heat");
  rho = prm.get_double("Density");
  cp  = prm.get_double("Specific heat");
  k   = prm.get_double("Thermal conductivity");
  parse_function(prm, "Source", source);
  parse_function(prm, "Initial temperature", initial);
  prm.enter_subsection("Boundary conditions");
  for (unsigned int i = 0; i < 4; ++i)
    {
      prm.enter_subsection(side_names[i]);
      bc_type[i] = prm.get("Type");
      parse_function(prm, "Value", bc_value[i]);
      h_coef[i] = prm.get_double("Heat transfer coefficient");
      parse_function(prm, "Ambient temperature", ambient[i]);
      prm.leave_subsection();
    }
  prm.leave_subsection();
  prm.leave_subsection();
  prm.enter_subsection("Time stepping");
  t0      = prm.get_double("Initial time");
  t_end   = prm.get_double("Final time");
  dt      = prm.get_double("Time step");
  n_steps = prm.get_integer("Number of steps");
  theta   = prm.get_double("Theta");
  prm.leave_subsection();
  prm.enter_subsection("Output");
  out_dir   = prm.get("Output directory");
  base      = prm.get("Base name");
  diag_file = prm.get("Diagnostics file");
  every     = prm.get_integer("Snapshot interval");
  prm.leave_subsection();
}

void HeatSolver::declare()
{
  declare_common(prm);
  prm.enter_subsection("Heat");
  for (const char *e : {"Density", "Specific heat", "Thermal conductivity", "Thermal diffusivity"})
    prm.declare_entry(e, "1", Patterns::Double(0));
  declare_function(prm, "Source");
  declare_function(prm, "Initial temperature");
  prm.enter_subsection("Boundary conditions");
  for (const auto &s : side_names)
    {
      prm.enter_subsection(s);
      prm.declare_entry("Boundary id", "0", Patterns::Integer(0, 3));
      prm.declare_entry("Type", "Dirichlet", Patterns::Selection("Dirichlet|Neumann|Insulated|Robin"));
      prm.declare_entry("Heat transfer coefficient", "0", Patterns::Double(0));
      declare_function(prm, "Value");
      declare_function(prm, "Ambient temperature");
      prm.leave_subsection();
    }
  prm.leave_subsection();
  prm.leave_subsection();
  prm.enter_subsection("Time stepping");
  prm.declare_entry("Initial time", "0", Patterns::Double());
  prm.declare_entry("Final time", "1", Patterns::Double());
  prm.declare_entry("Time step", "0.1", Patterns::Double(0));
  prm.declare_entry("Number of steps", "10", Patterns::Integer(1));
  prm.declare_entry("Method", "Crank–Nicolson", Patterns::Anything());
  prm.declare_entry("Theta", "0.5", Patterns::Double(0, 1));
  prm.leave_subsection();
}

void HeatSolver::assemble_matrices()
{
  const QGauss<2> quad(fe->degree + 1);
  const QGauss<1> face_quad(fe->degree + 1);
  FEValues<2> fv(*fe, quad, update_values | update_gradients | update_JxW_values);
  FEFaceValues<2> ffv(*fe, face_quad, update_values | update_JxW_values);
  const unsigned int n = fe->n_dofs_per_cell();
  FullMatrix<double> cm(n, n), ca(n, n);
  std::vector<types::global_dof_index> dofs(n);
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      fv.reinit(cell);
      cm = 0;
      ca = 0;
      for (const unsigned int q : fv.quadrature_point_indices())
        for (const unsigned int i : fv.dof_indices())
          for (const unsigned int j : fv.dof_indices())
            {
              cm(i, j) += rho * cp * fv.shape_value(i, q) * fv.shape_value(j, q) * fv.JxW(q);
              ca(i, j) += k * fv.shape_grad(i, q) * fv.shape_grad(j, q) * fv.JxW(q);
            }
      for (const auto &face : cell->face_iterators())
        if (face->at_boundary() && bc_type[face->boundary_id()] == "Robin")
          {
            ffv.reinit(cell, face);
            const double h = h_coef[face->boundary_id()];
            for (const unsigned int q : ffv.quadrature_point_indices())
              for (const unsigned int i : ffv.dof_indices())
                for (const unsigned int j : ffv.dof_indices())
                  ca(i, j) += h * ffv.shape_value(i, q) * ffv.shape_value(j, q) * ffv.JxW(q);
          }
      cell->get_dof_indices(dofs);
      for (unsigned int i = 0; i < n; ++i)
        for (unsigned int j = 0; j < n; ++j)
          {
            M.add(dofs[i], dofs[j], cm(i, j));
            A.add(dofs[i], dofs[j], ca(i, j));
          }
    }
  lhs.copy_from(M);
  lhs.add(theta * dt, A);
  rhs_mat.copy_from(M);
  rhs_mat.add(-(1 - theta) * dt, A);
}

void HeatSolver::assemble_load(const double t, Vector<double> &F)
{
  F = 0;
  source.set_time(t);
  for (auto &f : bc_value)
    f.set_time(t);
  for (auto &f : ambient)
    f.set_time(t);
  const QGauss<2> quad(fe->degree + 1);
  const QGauss<1> face_quad(fe->degree + 1);
  FEValues<2> fv(*fe, quad, update_values | update_quadrature_points | update_JxW_values);
  FEFaceValues<2> ffv(*fe, face_quad, update_values | update_quadrature_points | update_JxW_values);
  const unsigned int n = fe->n_dofs_per_cell();
  Vector<double> cb(n);
  std::vector<types::global_dof_index> dofs(n);
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      fv.reinit(cell);
      cb = 0;
      for (const unsigned int q : fv.quadrature_point_indices())
        {
          const double Q = source.value(fv.quadrature_point(q));
          for (const unsigned int i : fv.dof_indices())
            cb(i) += Q * fv.shape_value(i, q) * fv.JxW(q);
        }
      for (const auto &face : cell->face_iterators())
        if (face->at_boundary())
          {
            const auto id = face->boundary_id();
            if (bc_type[id] == "Dirichlet")
              continue;
            ffv.reinit(cell, face);
            for (const unsigned int q : ffv.quadrature_point_indices())
              {
                const auto &x = ffv.quadrature_point(q);
                const double g = bc_type[id] == "Robin" ? h_coef[id] * ambient[id].value(x) : bc_value[id].value(x);
                for (const unsigned int i : ffv.dof_indices())
                  cb(i) += g * ffv.shape_value(i, q) * ffv.JxW(q);
              }
          }
      cell->get_dof_indices(dofs);
      for (unsigned int i = 0; i < n; ++i)
        F(dofs[i]) += cb(i);
    }
}

void HeatSolver::record(const unsigned int step, const double t)
{
  const QGauss<2> quad(fe->degree + 1);
  FEValues<2> fv(*fe, quad, update_values | update_JxW_values);
  std::vector<double> v(quad.size());
  double integral = 0, area = 0;
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      fv.reinit(cell);
      fv.get_function_values(T, v);
      for (const unsigned int q : fv.quadrature_point_indices())
        {
          integral += v[q] * fv.JxW(q);
          area += fv.JxW(q);
        }
    }
  Json j;
  j.integer("step", step).num("time", t).num("min", *std::min_element(T.begin(), T.end()))
    .num("max", *std::max_element(T.begin(), T.end())).num("mean", integral / area);
  std::string s = j.dump();
  s.erase(std::remove(s.begin(), s.end(), '\n'), s.end());
  history.push_back(s);
}

void HeatSolver::snapshot(const unsigned int step, const double t)
{
  (void)step;
  DataOut<2> data_out;
  data_out.attach_dof_handler(dof_handler);
  data_out.add_data_vector(T, "T");
  data_out.build_patches(fe->degree);
  data_out.set_flags(DataOutBase::VtkFlags(t, step));
  std::ostringstream name;
  name << base << "-" << std::setw(4) << std::setfill('0') << snapshots.size() << ".vtu";
  std::ofstream f(out_dir + "/" + name.str());
  data_out.write_vtu(f);
  snapshots.emplace_back(t, name.str());
}

int HeatSolver::run()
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
  fe = std::make_unique<FE_Q<2>>(prm.get_integer("Finite element degree"));
  prm.leave_subsection();
  GridGenerator::subdivided_hyper_rectangle(tria, reps, p1, p2, true);
  tria.refine_global(global);
  dof_handler.distribute_dofs(*fe);
  DynamicSparsityPattern dsp(dof_handler.n_dofs());
  DoFTools::make_sparsity_pattern(dof_handler, dsp);
  sparsity.copy_from(dsp);
  for (auto *m : {&M, &A, &lhs, &rhs_mat, &system})
    m->reinit(sparsity);
  std::filesystem::create_directories(out_dir);
  std::cout << "PDE LAB deal.II heat solver (deal.II " << DEAL_II_PACKAGE_VERSION << "): " << tria.n_active_cells()
            << " cells, " << dof_handler.n_dofs() << " dofs, " << n_steps << " steps, theta = " << theta << std::endl;
  assemble_matrices();

  T.reinit(dof_handler.n_dofs());
  initial.set_time(t0);
  VectorTools::interpolate(dof_handler, initial, T);
  record(0, t0);
  snapshot(0, t0);

  Vector<double> F_old(dof_handler.n_dofs()), F_new(dof_handler.n_dofs()), b(dof_handler.n_dofs()),
    tmp(dof_handler.n_dofs());
  assemble_load(t0, F_old);
  unsigned long total_it = 0;
  double max_res = 0;
  try
    {
      for (unsigned int n = 1; n <= n_steps; ++n)
        {
          const double t = t0 + n * dt;
          assemble_load(t, F_new);
          rhs_mat.vmult(b, T);
          tmp = F_new;
          tmp *= theta * dt;
          b += tmp;
          tmp = F_old;
          tmp *= (1 - theta) * dt;
          b += tmp;
          system.copy_from(lhs);
          std::map<types::global_dof_index, double> bv;
          for (unsigned int i = 0; i < 4; ++i)
            if (bc_type[i] == "Dirichlet")
              {
                bc_value[i].set_time(t);
                VectorTools::interpolate_boundary_values(dof_handler, i, bc_value[i], bv);
              }
          Vector<double> Tn(T);
          MatrixTools::apply_boundary_values(bv, system, Tn, b, true);
          const SolveInfo info = solve(ls, system, Tn, b);
          total_it += info.iterations;
          max_res = std::max(max_res, info.relative_residual);
          T = Tn;
          F_old = F_new;
          record(n, t);
          if (n % every == 0 || n == n_steps)
            snapshot(n, t);
          if (n % std::max(1u, n_steps / 100) == 0)
            {
              progress(double(n) / n_steps);
              std::cout << "step " << n << "/" << n_steps << "  t = " << t << " s  T in ["
                        << *std::min_element(T.begin(), T.end()) << ", " << *std::max_element(T.begin(), T.end())
                        << "] K" << std::endl;
            }
        }
    }
  catch (const SolverControl::NoConvergence &e)
    {
      std::ostringstream msg;
      msg << ls.solver << " did not converge in " << e.last_step << " iterations (residual " << e.last_residual
          << "). Increase the iteration limit, loosen the tolerance, or use a stronger preconditioner.";
      std::cout << "ERROR: " << msg.str() << std::endl;
      Json j;
      j.str("backend", "dealii").str("solver", "heat").boolean("converged", false).str("error", msg.str());
      j.write(diag_file);
      return 4;
    }

  std::vector<std::pair<double, std::string>> pvd = snapshots;
  std::ofstream pvd_file(out_dir + "/" + base + ".pvd");
  DataOutBase::write_pvd_record(pvd_file, pvd);

  std::string hist = "[", snaps = "[", outs = "[\"" + out_dir + "/" + base + ".pvd\"";
  for (unsigned int i = 0; i < history.size(); ++i)
    hist += (i ? ", " : "") + history[i];
  for (unsigned int i = 0; i < snapshots.size(); ++i)
    {
      std::ostringstream o;
      o << std::setprecision(17) << snapshots[i].first;
      snaps += std::string(i ? ", " : "") + "{\"time\": " + o.str() + ", \"file\": \"" + out_dir + "/" +
               snapshots[i].second + "\"}";
      outs += ", \"" + out_dir + "/" + snapshots[i].second + "\"";
    }
  Json lsj, j;
  lsj.str("type", ls.solver).str("preconditioner", ls.preconditioner).integer("iterations_total", total_it)
    .num("iterations_per_step", double(total_it) / n_steps).num("max_relative_residual", max_res);
  j.str("backend", "dealii")
    .str("solver", "heat")
    .str("method", "FE_Q(" + std::to_string(fe->degree) + ") + theta-method, deal.II " DEAL_II_PACKAGE_VERSION)
    .boolean("converged", true)
    .integer("n_cells", tria.n_active_cells())
    .integer("n_dofs", dof_handler.n_dofs())
    .integer("time_steps", n_steps)
    .raw("linear_solver", lsj.dump())
    .raw("fields", "[{\"name\": \"T\", \"type\": \"scalar\", \"unit\": \"K\"}]")
    .raw("time_history", hist + "]")
    .raw("snapshots", snaps + "]")
    .raw("outputs", outs + "]")
    .num("runtime_s", timer.wall_time());
  j.write(diag_file);
  progress(1.0);
  std::cout << "Done." << std::endl;
  return 0;
}

int main(int argc, char **argv)
{
  if (argc < 2)
    {
      std::cerr << "usage: heat_solver parameters.prm" << std::endl;
      return 2;
    }
  try
    {
      HeatSolver solver(argv[1]);
      return solver.run();
    }
  catch (const std::exception &e)
    {
      std::cerr << "ERROR: " << e.what() << std::endl;
      return 1;
    }
}
