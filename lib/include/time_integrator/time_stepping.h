/* ---------------------------------------------------------------------
 *
 * Copyright (C) 2022 - 2026 by CNR-ISMAR
 *
 * This code, as the deal.II library is free software; you can use it,
 * redistribute it, and/or modify it under the terms of the GNU Lesser
 * General Public License as published by the Free Software Foundation;
 * either version 2.1 of the License, or (at your option) any later
 * version. The full text of the license can be found in the file
 * LICENSE.md at the top level directory of deal.II.
 *
 * ---------------------------------------------------------------------

 *
 * Author: Luca Arpaia, 2023
 *         Giuseppe Orlando, 2026
 */
#ifndef TIMESTEPPING_H
#define TIMESTEPPING_H

/**
 * Namespace containing the time stepping methods
 * not coded in Deal.II base/time_stepping.h
 */

namespace TimeSteppingOceano
{

  using namespace dealii;

  // In this file we have coded the timestepping method that are not available
  // in deal.II. One example are the Strong-Stability-Preserving Runge-Kutta
  // schemes. We use the similar structure of the original Deal.II timestepping
  // classes. In the following a list of the timestepping scheme that we
  // have added for Oceano:
  enum runge_kutta_method_oceano
  {
    /**
     * Forward Euler method, first order.
     */
    FORWARD_EULER,
    /**
     * Backward Euler method, first order.
     */
    BACKWARD_EULER,
    /**
     * Second order Runge-Kutta method coded in the Strong Stability Preserving
     * form of @cite gottlieb2001strong.
     */
    SSP_SECOND_ORDER,
    /**
     * Third order Strong Stability Preserving (SSP) Runge-Kutta method
     * (SSP time discretizations are also called Total Variation Diminishing
     * (TVD) methods in the literature, see @cite gottlieb2001strong).
     */
    SSP_THIRD_ORDER,
    /**
     * Classical fourth order Runge-Kutta method.
     */
    RK_CLASSIC_FOURTH_ORDER,
    /**
     * Second order three stage scheme of (Giraldo et al. 2012).
     */
    THREE_STAGE_SECOND_ORDER,
    /**
     * Trapezoidal-BDF2
     */
    TRAPEZOIDAL_BDF2,

    /**
     * Invalid.
     */
    invalid
  };



  // The ExplicitRungeKutta class could have been derived from RungeKutta
  // implementing a specific class of explicit methods. We did something even simpler
  // just cherry-picking what needed from the ExplicitRungeKutta class.
  // This is a constructor that initialize the Runge-Kutta tables with the
  // the coefficients and a function that retrieve such coefficients that are protected.
  // For the coefficient variable we have left the Deal.II names taken from the
  // Runge-Kutta literature `a`, `b` and `c`.
  class ExplicitRungeKutta
  {
  public:
    /**
     * Constructor. This function calls initialize(runge_kutta_method).
     */
    ExplicitRungeKutta(const runge_kutta_method_oceano method);
    /**
     * Destructor
     */
    ~ExplicitRungeKutta() = default;
    /**
     * Initialize the explicit Runge-Kutta method.
     */
    void
    initialize(const runge_kutta_method_oceano method);

    /**
     * Get the coefficients of the scheme.
     * Note that here vector `a` and `b` are the conventional definition in terms of a
     * Butcher tableau.
     */
    void
    get_coefficients(std::vector<std::vector<double>> &a,
                     std::vector<double>              &b,
                     std::vector<double>              &c) const;

    protected:
    /**
     * Number of stages of the Runge-Kutta method.
     */
    unsigned int n_stages;

    /**
     * SSP tableau coefficients.
     */
      std::vector<std::vector<double>> a;
    /**
     * SSP tableau coefficients.
     */
      std::vector<double> b;
    /**
     * Butcher tableau coefficients.
     */
      std::vector<double> c;
  };



  ExplicitRungeKutta::ExplicitRungeKutta(
    const runge_kutta_method_oceano method)
  {
    ExplicitRungeKutta::initialize(method);
  }

  void
  ExplicitRungeKutta::initialize(const runge_kutta_method_oceano method)
  {

    switch (method)
      {
        case (FORWARD_EULER):

        // Forward Euler: one-stage, first-order explicit scheme.
        //
        // Standard Butcher tableau:
        //      0 | 0
        //     ---|---
        //        | 1
        //
        // The only stage is Y_1 = U^n, and the final update is:
        //     U^{n+1} = U^n + dt * F(Y_1).
        //
        // Note: a = {{1.0}} does not represent the standard Butcher
        // matrix A = {{0.0}}. In this implementation, a stores the
        // coefficient used to advance the solution, rather than
        // the coefficient defining the initial stage.

          {
            this->n_stages = 1;
            std::vector<double> tmp; // create a temporary vector to hold the coefficients for the current stage
            tmp.resize(1); // resize the temporary vector to hold one coefficient
            tmp[0] = 1.0; // set the coefficient for the first stage to 1.0
            this->a.push_back(tmp); // append a copy of the temporary vector to the row of a, since a is a vector of vectors
            this->b.push_back(1.0); // append the coefficient for the final update to the vector b
            this->c.push_back(0.0); // append the time at which the first stage is evaluated to the vector c

            break;
          }
        case (SSP_SECOND_ORDER):

          // SSP Runge-Kutta: two-stage, second-order explicit scheme.
          //
          // Standard Butcher tableau:
          //      0 | 0   0
          //      1 | 1   0
          //     ---|--------
          //        | 1/2 1/2
          //
          // Stage equations:
          //     Y_1 = U^n
          //     Y_2 = U^n + dt * F(Y_1)
          //
          // Final update:
          //     U^{n+1} = U^n + dt/2 * [F(Y_1) + F(Y_2)].
          //
          // The first row of the Butcher matrix A is zero and is omitted.
          // Therefore, a stores only the coefficients needed to compute Y_2:
          //     a = {{1.0}}
          //     b = {0.5, 0.5}
          //     c = {0.0, 1.0}

          {
            this->n_stages = 2;
            this->b.reserve(this->n_stages); // 
            this->c.reserve(this->n_stages);
            std::vector<double> tmp;
            tmp.resize(1);
            tmp[0] = 1.0;
            this->a.push_back(tmp);
            this->b.push_back(1.0 / 2.0);
            this->b.push_back(1.0 / 2.0);
            this->c.push_back(0.0);
            this->c.push_back(1.0);

            break;
          }
        case (SSP_THIRD_ORDER):

        // SSP Runge-Kutta: three-stage, third-order explicit scheme.
        //
        // Standard Butcher tableau:
        //      0   | 0   0   0
        //      1   | 1   0   0
        //      1/2 | 1/4 1/4 0
        //     -----|--------------
        //          | 1/6 1/6 2/3
        //
        // Stage equations:
        //     Y_1 = U^n
        //     Y_2 = U^n + dt * F(Y_1)
        //     Y_3 = U^n + dt/4 * [F(Y_1) + F(Y_2)]
        //
        // Final update:
        //     U^{n+1} = U^n + dt *
        //               [F(Y_1)/6 + F(Y_2)/6 + 2*F(Y_3)/3].
        //
        // The first row of the Butcher matrix A is zero and is omitted.
        // The remaining rows are stored in a:
        //     a = {{1.0}, {0.25, 0.25}}
        //     b = {1/6, 1/6, 2/3}
        //     c = {0.0, 1.0, 0.5}
        // Note that a is not a mathematical matrix, but a vector of vectors, so it can have different lengths for each row. 
        // The first row of a has length 1, and the second row has length 2.
          {
            this->n_stages = 3;
            // reserve, reserve the space for the vectors b and c to avoid multiple reallocations during push_back operations
            this->b.reserve(this->n_stages); // size = 0, capacity >= n_stages, b = {}
            this->c.reserve(this->n_stages); // size = 0, capacity >= n_stages, c = {}
            this->b.push_back(1.0 / 6.0); // size = 1, capacity >= n_stages, b = {1/6}
            this->b.push_back(1.0 / 6.0); // size = 2, capacity >= n_stages, b = {1/6, 1/6}
            this->b.push_back(2.0 / 3.0); // size = 3, capacity >= n_stages, b = {1/6, 1/6, 2/3}
            this->c.push_back(0.0);
            this->c.push_back(1.0);
            this->c.push_back(0.5);
            std::vector<double> tmp;
            // The first zero row of A is omitted.
            // this->a.push_back(tmp);
            tmp.resize(1);
            tmp[0] = 1.0;
            this->a.push_back(tmp);
            tmp.resize(2);
            tmp[0] = 1.0 / 4.0;
            tmp[1] = 1.0 / 4.0;
            this->a.push_back(tmp);

            break;
          }
        case (RK_CLASSIC_FOURTH_ORDER):
        // Classical Runge-Kutta: four-stage, fourth-order explicit scheme.
        //
        // Standard Butcher tableau:
        //
        //      0   |  0    0    0    0
        //     1/2  | 1/2   0    0    0
        //     1/2  |  0   1/2   0    0
        //      1   |  0    0    1    0
        //    ------|--------------------
        //          | 1/6  1/3  1/3  1/6
        //
        // Stage equations:
        //     Y_1 = U^n
        //     Y_2 = U^n + dt/2 * F(Y_1)
        //     Y_3 = U^n + dt/2 * F(Y_2)
        //     Y_4 = U^n + dt   * F(Y_3)
        //
        // Final update:
        //     U^{n+1} = U^n + dt/6 *
        //               [F(Y_1) + 2*F(Y_2) + 2*F(Y_3) + F(Y_4)].
        //
        // The first zero row of the Butcher matrix A is omitted.
        // Only the strictly lower-triangular coefficients are stored:
        //
        //     a = {{0.5}, {0.0, 0.5}, {0.0, 0.0, 1.0}}
        //     b = {1/6, 1/3, 1/3, 1/6}
        //     c = {0.0, 0.5, 0.5, 1.0}
          {
            this->n_stages = 4;
            this->b.reserve(this->n_stages);
            this->c.reserve(this->n_stages);
            std::vector<double> tmp;
            //this->a.push_back(tmp);
            tmp.resize(1);
            tmp[0] = 0.5;
            this->a.push_back(tmp);
            tmp.resize(2);
            tmp[0] = 0.0;
            tmp[1] = 0.5;
            this->a.push_back(tmp);
            tmp.resize(3);
            tmp[0] = 0.0;
            tmp[1] = 0.0;
            tmp[2] = 1.0;
            this->a.push_back(tmp);
            this->b.push_back(1.0 / 6.0);
            this->b.push_back(1.0 / 3.0);
            this->b.push_back(1.0 / 3.0);
            this->b.push_back(1.0 / 6.0);
            this->c.push_back(0.0);
            this->c.push_back(0.5);
            this->c.push_back(0.5);
            this->c.push_back(1.0);

            break;
          }
        case (THREE_STAGE_SECOND_ORDER):
        // Three-stage, second-order explicit Runge-Kutta scheme.
        //
        // In the reference paper, chi_paper = 1 - 1/sqrt(2).
        // Here, chi = 2*chi_paper = 2 - sqrt(2).
        //
        // Standard Butcher tableau (using the code notation):
        //
        //      0   |  0          0          0
        //     chi  | chi         0          0
        //      1   | 1-a32      a32         0
        //    ------|--------------------------------
        //          | 1/2-chi/4  1/2-chi/4  chi/2
        //
        // with a32 = 1/2.
        //
        // The first zero row of A is omitted.
        // The remaining rows are stored in compact form:
        //
        //     a = {{chi}, {1-a32, a32}}
        //     b = {1/2-chi/4, 1/2-chi/4, chi/2}
        //     c = {0, chi, 1}
        // This explicit scheme is paired with the implicit TR-BDF2
        // scheme in the three-stage, second-order IMEX method.
          {
            // The paper defines b2 = (1-2*chi_paper)/(4*chi_paper).
            // Since chi = 2*chi_paper, this becomes 1/(2*chi)-1/2.
            // For chi = 2-sqrt(2), this is exactly equal to 1/2-chi/4.
            // In this scheme, b1 = b2.
            const double chi = 2.0 - std::sqrt(2.0);
            const double a32 = 1.0 / 2.0;
            this->n_stages = 3;
            this->b.reserve(this->n_stages);
            this->c.reserve(this->n_stages);
            this->b.push_back(1.0 / 2.0 - chi / 4.0);
            this->b.push_back(1.0 / 2.0 - chi / 4.0);
            this->b.push_back(chi / 2.0);
            this->c.push_back(0.0);
            this->c.push_back(chi);
            this->c.push_back(1.0);
            std::vector<double> tmp;
            //this->a.push_back(tmp);
            tmp.resize(1);
            tmp[0] = chi;
            this->a.push_back(tmp);
            tmp.resize(2);
            tmp[0] = 1.0 - a32;
            tmp[1] = a32;
            this->a.push_back(tmp);

            break;
          }

        default:
          {
            AssertThrow(
              false, ExcMessage("Unimplemented explicit Runge-Kutta method."));
          }
      }
  }

  void
  ExplicitRungeKutta::get_coefficients(
    std::vector<std::vector<double>> &a,
    std::vector<double>              &b,
    std::vector<double>              &c) const
  {
    a = this->a;

    b.resize(this->b.size());
    b = this->b;

    c.resize(this->c.size());
    c = this->c;
  }



  // The ImplicitRungeKutta class could have been derived from RungeKutta
  // implementing a specific class of diagonally implicit methods (DIRK).
  // We did something even simpler
  // just cherry-picking what needed from the ExplicitRungeKutta class.
  // This is a constructor that initialize the Runge-Kutta tables with the
  // the coefficients and a function that retrieve such coefficients that are protected.
  // For the coefficient variable we have left the Deal.II names taken from the
  // Runge-Kutta literature `a`, `b` and `c`.  The lower triangular and the
  // diagonal part are stored separetaly with the diagonal coefficients that are
  // in are in `d`. This is because the latter does not go into the resiudal but
  // goes to modify the mass matrix.
  class ImplicitRungeKutta
  {
  public:
    /**
     * Constructor. This function calls initialize(runge_kutta_method).
     */
    ImplicitRungeKutta(const runge_kutta_method_oceano method);
    /**
     * Initialize the implicit Runge-Kutta method.
     */
    void
    initialize(const runge_kutta_method_oceano method);

    /**
     * Get the coefficients of the scheme
     */
    void
    get_coefficients(std::vector<std::vector<double>> &a,
                     std::vector<double>              &b,
                     std::vector<double>              &c,
                     std::vector<double>              &d) const;

    protected:
    /**
     * Number of stages of the Runge-Kutta method.
     */
    unsigned int n_stages;

    /**
     * SSP tableau coefficients.
     */

    /**
     * Strictly lower-triangular Butcher coefficients,
     * stored in compact form (excluding the first zero row).
     */

      std::vector<std::vector<double>> a;
    
      /**
     * Diagonal implicit coefficients for the next-stage solves.
     * The last entry controls the implicitness of the final update.
     */
      std::vector<double> d;
    
      /**
     * Weights for the final solution update.
     */
      std::vector<double> b;

    /**
     * Stage time locations.
     */
      std::vector<double> c;
  };



  ImplicitRungeKutta::ImplicitRungeKutta(
    const runge_kutta_method_oceano method)
  {
    ImplicitRungeKutta::initialize(method);
  }

  void
  ImplicitRungeKutta::initialize(const runge_kutta_method_oceano method)
  {

    switch (method)
      {
        case (BACKWARD_EULER):
        // Backward Euler: first-order implicit scheme.
        //
        // Standard Butcher tableau:
        //      1 | 1
        //     ---|---
        //        | 1
        //
        // Equivalent representation including the initial state:
        //      0 | 0  0
        //      1 | 0  1
        //     ---|------
        //        | 0  1
        //
        // Final update:
        //     U^{n+1} = U^n + dt * F(U^{n+1}).
        //
        // Implementation-specific storage:
        //     a = {{0.0}}
        //     b = {0.0}
        //     c = {1.0}
        //     d = {1.0}
        //
        // The implicit coefficient is stored in d rather than a.
        // It modifies the system matrix used to compute U^{n+1}.
        // No separate explicit final combination is required, because:
        // Backward Euler is a stiffly accurate implicit scheme:
        // the last row of the Butcher matrix A coincides with the weights b.
        // Therefore, the final solution coincides with the last implicit
        // stage (U^{n+1} = Y_2). The implicit solve directly provides
        // U^{n+1}, without requiring a separate final reconstruction.

          {
            this->n_stages = 1;
            std::vector<double> tmp;
            tmp.resize(1);
            tmp[0] = 0.0;
            this->a.push_back(tmp);
            this->b.push_back(0.0);
            this->c.push_back(1.0);
            this->d.push_back(1.0);

            break;
          }
          /*
          {
            this->n_stages = 1;
            std::vector<double> tmp;
            tmp.resize(1);
            tmp[0] = 1.0;
            this->a.push_back(tmp);
            this->b.push_back(1.0);
            this->c.push_back(0.0);
            this->d.push_back(0.0);
            break;
          }
          */

        case (TRAPEZOIDAL_BDF2):
        // TR-BDF2: three-stage, second-order implicit Runge-Kutta scheme.
        //
        // In the reference paper, chi_paper = 1 - 1/sqrt(2).
        // Here, chi = 2*chi_paper = 2 - sqrt(2).
        //
        // Standard Butcher tableau (using the code notation):
        //
        //       0  |   0           0           0
        //      chi |  chi/2       chi/2        0
        //       1  |  1/(2sqrt2)  1/(2sqrt2)  chi/2
        //     -----|-----------------------------------
        //          |  1/2-chi/4   1/2-chi/4   chi/2
        //
        // Define:
        //     gamma = chi/2 = 1 - 1/sqrt(2)
        //     beta  = 1/(2sqrt(2)) = 1/2 - chi/4
        //
        // Stage equations:
        //     Y_1 = U^n
        //
        //     Y_2 = U^n + dt * gamma * [F(Y_1) + F(Y_2)]
        //
        //     Y_3 = U^n + dt *
        //           [beta*F(Y_1) + beta*F(Y_2) + gamma*F(Y_3)]
        //
        // Final update:
        //     U^{n+1} = U^n + dt *
        //               [beta*F(Y_1) + beta*F(Y_2) + gamma*F(Y_3)]
        //
        // The implicit scheme is stiffly accurate:
        // the last row of the Butcher matrix coincides with the weights b.
        // Therefore, for the implicit scheme alone, U^{n+1} = Y_3.
        //
        // Implementation-specific storage:
        //     a = {{gamma}, {beta, beta}}
        //     b = {beta, beta, gamma}
        //     c = {0, chi, 1}
        //     d = {gamma, gamma, 0}
        //
        // The first zero row of A is omitted.
        // The strictly lower-triangular coefficients are stored in a,
        // while the diagonal implicit coefficients are stored in d.
        //
        // Specifically:
        //     d[0] = A_22 = gamma  -> implicit solve for Y_2
        //     d[1] = A_33 = gamma  -> implicit solve for Y_3
        //     d[2] = 0             -> no additional implicit solve
        //                             for the final reconstruction.
        //
        // When paired with an explicit Runge-Kutta scheme in an IMEX
        // method, the final solution may differ from Y_3 because of
        // the explicit contributions. The final update therefore
        // combines the explicit and implicit stage residuals.
          {
            const double chi = 2.0 - std::sqrt(2.0);
            this->n_stages = 3;
            this->b.reserve(this->n_stages);
            this->c.reserve(this->n_stages);
            this->d.reserve(this->n_stages);
            this->b.push_back(1.0 / 2.0 - chi / 4.0);
            this->b.push_back(1.0 / 2.0 - chi / 4.0);
            this->b.push_back(chi / 2.0);
            this->c.push_back(0.0);
            this->c.push_back(chi);
            this->c.push_back(1.0);
            std::vector<double> tmp;
            //this->a.push_back(tmp);
            tmp.resize(1);
            tmp[0] = chi / 2.0;
            this->a.push_back(tmp);
            tmp.resize(2);
            tmp[0] = 1.0 / (2.0 * sqrt(2.0));
            tmp[1] = 1.0 / (2.0 * sqrt(2.0));
            this->a.push_back(tmp);
            this->d.push_back(chi / 2.0);
            this->d.push_back(1.0 - 1.0 / sqrt(2.0));
            this->d.push_back(0.0);

            break;
          }

        default:
          {
            AssertThrow(
              false, ExcMessage("Unimplemented implicit Runge-Kutta method."));
          }
      }
  }

  void
  ImplicitRungeKutta::get_coefficients(
    std::vector<std::vector<double>> &a,
    std::vector<double>              &b,
    std::vector<double>              &c,
    std::vector<double>              &d) const
  {
    a = this->a;

    b.resize(this->b.size());
    b = this->b;

    c.resize(this->c.size());
    c = this->c;

    d.resize(this->d.size());
    d = this->d;
  }
} // namespace TimeSteppingOceano

#endif //TIMESTEPPING_H
