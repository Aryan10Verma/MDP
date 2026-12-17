// Shared helpers for PDE LAB deal.II solvers: .prm contract declarations,
// linear solver selection, progress lines and diagnostics.json output.
// See docs/prm-contract.md.
#pragma once

#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/parsed_function.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace pdelab
{
  using namespace dealii;

  inline const std::array<std::string, 4> side_names = {{"Left", "Right", "Bottom", "Top"}};

  inline void declare_common(ParameterHandler &prm)
  {
    prm.declare_entry("Contract version", "1.0", Patterns::Anything());
    prm.declare_entry("Problem", "", Patterns::Anything());
    prm.declare_entry("Run name", "", Patterns::Anything());
    prm.enter_subsection("Geometry");
    prm.declare_entry("Origin x", "0", Patterns::Double());
    prm.declare_entry("Origin y", "0", Patterns::Double());
    prm.declare_entry("Width", "1", Patterns::Double(0));
    prm.declare_entry("Height", "1", Patterns::Double(0));
    prm.leave_subsection();
    prm.enter_subsection("Mesh");
    prm.declare_entry("Subdivisions x", "8", Patterns::Integer(1));
    prm.declare_entry("Subdivisions y", "8", Patterns::Integer(1));
    prm.declare_entry("Global refinement", "3", Patterns::Integer(0));
    prm.declare_entry("Finite element degree", "1", Patterns::Integer(1, 4));
    prm.declare_entry("Adaptive refinement", "false", Patterns::Bool());
    prm.declare_entry("Maximum refinement level", "0", Patterns::Integer(0));
    prm.leave_subsection();
    prm.enter_subsection("Linear solver");
    prm.declare_entry("Solver", "CG", Patterns::Selection("CG|GMRES|Direct"));
    prm.declare_entry("Preconditioner", "SSOR", Patterns::Selection("Identity|None|Jacobi|SSOR"));
    prm.declare_entry("Max iterations", "1000", Patterns::Integer(1));
    prm.declare_entry("Relative tolerance", "1e-10", Patterns::Double(0));
    prm.declare_entry("Absolute tolerance", "1e-12", Patterns::Double(0));
    prm.leave_subsection();
    prm.enter_subsection("Output");
    prm.declare_entry("Output directory", "output", Patterns::Anything());
    prm.declare_entry("Base name", "solution", Patterns::Anything());
    prm.declare_entry("Snapshot interval", "1", Patterns::Integer(1));
    prm.declare_entry("Diagnostics file", "diagnostics.json", Patterns::Anything());
    prm.leave_subsection();
  }

  inline void declare_function(ParameterHandler &prm, const std::string &name)
  {
    prm.enter_subsection(name);
    Functions::ParsedFunction<2>::declare_parameters(prm, 1);
    prm.leave_subsection();
  }

  inline void parse_function(ParameterHandler &prm, const std::string &name, Functions::ParsedFunction<2> &f)
  {
    prm.enter_subsection(name);
    f.parse_parameters(prm);
    prm.leave_subsection();
  }

  struct LinearSolverSettings
  {
    std::string solver, preconditioner;
    unsigned int max_iterations;
    double rtol, atol;

    void parse(ParameterHandler &prm)
    {
      prm.enter_subsection("Linear solver");
      solver         = prm.get("Solver");
      preconditioner = prm.get("Preconditioner");
      max_iterations = prm.get_integer("Max iterations");
      rtol           = prm.get_double("Relative tolerance");
      atol           = prm.get_double("Absolute tolerance");
      prm.leave_subsection();
    }
  };

  struct SolveInfo
  {
    unsigned int iterations = 0;
    double       relative_residual = 0;
  };

  // Solve A x = b with the requested method. Throws SolverControl::NoConvergence on failure.
  inline SolveInfo solve(const LinearSolverSettings &s, const SparseMatrix<double> &A, Vector<double> &x,
                         const Vector<double> &b)
  {
    SolveInfo info;
    const double bnorm = b.l2_norm();
    if (bnorm == 0)
      {
        x = 0;
        return info;
      }
    if (s.solver == "Direct")
      {
        SparseDirectUMFPACK direct;
        direct.initialize(A);
        direct.vmult(x, b);
        info.iterations = 1;
      }
    else
      {
        SolverControl control(s.max_iterations, std::max(s.atol, s.rtol * bnorm));
        auto run = [&](const auto &P) {
          if (s.solver == "CG")
            {
              SolverCG<Vector<double>> cg(control);
              cg.solve(A, x, b, P);
            }
          else
            {
              SolverGMRES<Vector<double>> gmres(control);
              gmres.solve(A, x, b, P);
            }
        };
        if (s.preconditioner == "Jacobi")
          {
            PreconditionJacobi<SparseMatrix<double>> P;
            P.initialize(A, 1.0);
            run(P);
          }
        else if (s.preconditioner == "SSOR")
          {
            PreconditionSSOR<SparseMatrix<double>> P;
            P.initialize(A, 1.2);
            run(P);
          }
        else
          run(PreconditionIdentity());
        info.iterations = control.last_step();
      }
    Vector<double> r(b.size());
    A.vmult(r, x);
    r -= b;
    info.relative_residual = r.l2_norm() / bnorm;
    return info;
  }

  inline void progress(const double f)
  {
    std::cout << "PROGRESS " << std::fixed << std::setprecision(4) << std::min(1.0, std::max(0.0, f))
              << std::defaultfloat << std::endl;
  }

  // Minimal JSON writer for diagnostics.json (flat keys + raw JSON values).
  class Json
  {
  public:
    Json &num(const std::string &k, const double v)
    {
      std::ostringstream o;
      o << std::setprecision(17) << v;
      return raw(k, o.str());
    }
    Json &integer(const std::string &k, const long long v) { return raw(k, std::to_string(v)); }
    Json &boolean(const std::string &k, const bool v) { return raw(k, v ? "true" : "false"); }
    Json &str(const std::string &k, const std::string &v) { return raw(k, quote(v)); }
    Json &raw(const std::string &k, const std::string &v)
    {
      items.emplace_back(quote(k) + ": " + v);
      return *this;
    }
    std::string dump() const
    {
      std::string s = "{";
      for (unsigned int i = 0; i < items.size(); ++i)
        s += (i ? ",\n  " : "\n  ") + items[i];
      return s + "\n}";
    }
    static std::string quote(const std::string &v)
    {
      std::string o = "\"";
      for (const char c : v)
        {
          if (c == '"' || c == '\\')
            o += '\\';
          if (c == '\n')
            {
              o += "\\n";
              continue;
            }
          o += c;
        }
      return o + "\"";
    }
    void write(const std::string &file) const
    {
      std::ofstream f(file);
      f << dump() << std::endl;
    }

  private:
    std::vector<std::string> items;
  };
} // namespace pdelab
