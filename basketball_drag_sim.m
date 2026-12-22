function results = basketball_drag_sim()
% BASKETBALL_DRAG_SIM  2-point and 3-point basketball shot simulation via RK4.
%   Compares the drag-free ideal model (k = 0) against the quadratic aerodynamic
%   drag model F_d = 0.5 * rho * C_d * A * v^2, computing rim entry angle
%   theta_D, effective clearance w_eff, shortfall dx_short, and energy loss.
%
%   Unified FIBA Size 7 & ISA 15 degC standard parameters (SI units):
%     g = 9.81 m/s^2, rho = 1.225 kg/m^3, m = 0.624 kg, d_b = 0.239 m,
%     C_d = 0.50, h0 = 2.00 m, H = 3.05 m, d_r = 0.45 m, D = [4.20, 6.75] m.

    clc;

    % --- 1. Unified FIBA Size 7 & ISA constants ---
    g   = 9.81;
    rho = 1.225;
    m   = 0.624;
    d_b = 0.239;
    C_d = 0.50;
    A   = pi * (d_b / 2)^2;
    b   = 0.5 * rho * C_d * A;
    k   = b / m;

    H   = 3.05;
    d_r = 0.45;
    h0  = 2.00;
    dh  = H - h0;

    labels = {'2-pt', '3-pt'};
    D_list = [4.20, 6.75];
    alpha_grid = 40:0.25:70;
    dt = 0.001;

    results = struct();
    fig = figure('Name', 'Basketball Shot Trajectories: Ideal vs. Quadratic Drag', ...
                 'Color', 'w', 'Position', [100, 100, 1080, 440]);

    for i = 1:length(D_list)
        label = labels{i};
        D = D_list(i);

        best_v = inf;
        best_alpha = 0;
        best_v_ideal = 0;

        for alpha = alpha_grid
            v_id = ideal_v0(alpha, D, g, dh);
            v_real = solve_v0(alpha, D, g, dh, h0, H, k, b, m, dt);
            if ~isempty(v_id) && ~isempty(v_real)
                if v_real < best_v
                    best_v = v_real;
                    best_alpha = alpha;
                    best_v_ideal = v_id;
                end
            end
        end

        % Simulate 3 cases: (1) ideal k=0, (2) real drag compensated, (3) shortfall
        sim_id    = simulate(best_alpha, best_v_ideal, h0, H, 0.0, 0.0, m, g, dt);
        sim_real  = simulate(best_alpha, best_v,       h0, H, k,   b,   m, g, dt);
        sim_short = simulate(best_alpha, best_v_ideal, h0, H, k,   b,   m, g, dt);

        dx_short    = D - sim_short.x_c;
        w_eff_cm    = (d_r * sind(sim_real.theta_D) - d_b) * 100.0;
        closure_err = abs(sim_real.dE_lost + sim_real.U_drag);

        fprintf('=== %s Shot (D = %.2f m) ===\n', label, D);
        fprintf('  Min-v0 launch angle (with drag) : %.2f deg\n', best_alpha);
        fprintf('  Ideal launch speed (k = 0)      : %.3f m/s\n', best_v_ideal);
        fprintf('  Real launch speed (C_d = %.2f)  : %.3f m/s (+%.2f%%)\n', ...
                C_d, best_v, 100.0 * (best_v - best_v_ideal) / best_v_ideal);
        fprintf('  Shortfall using v0_id in air    : %.3f m\n', dx_short);
        fprintf('  Rim entry angle theta_D (drag)  : %.2f deg (ideal: %.2f deg)\n', ...
                sim_real.theta_D, sim_id.theta_D);
        fprintf('  Effective rim clearance w_eff   : %.2f cm\n', w_eff_cm);
        fprintf('  Flight time t_f / Apex y_max    : %.3f s / %.2f m\n', ...
                sim_real.tf, sim_real.y_max);
        fprintf('  Aerodynamic drag work U_drag    : %.4f J\n', sim_real.U_drag);
        fprintf('  Dissipated energy dE_lost       : %.4f J (closure err: %.2e J)\n\n', ...
                sim_real.dE_lost, closure_err);

        results(i).label = label;
        results(i).D = D;
        results(i).best_alpha = best_alpha;
        results(i).best_v_ideal = best_v_ideal;
        results(i).best_v = best_v;
        results(i).dx_short = dx_short;
        results(i).theta_D_real = sim_real.theta_D;
        results(i).theta_D_ideal = sim_id.theta_D;
        results(i).w_eff_cm = w_eff_cm;
        results(i).dE_lost = sim_real.dE_lost;
        results(i).U_drag = sim_real.U_drag;
        results(i).closure_err = closure_err;

        subplot(1, 2, i);
        hold on;
        plot(sim_id.path_x, sim_id.path_y, '--', 'Color', [0.00, 0.35, 0.61], 'LineWidth', 1.7);
        plot(sim_real.path_x, sim_real.path_y, '-', 'Color', [0.84, 0.37, 0.00], 'LineWidth', 2.0);
        plot(sim_short.path_x, sim_short.path_y, ':', 'Color', [0.35, 0.35, 0.35], 'LineWidth', 1.6);
        plot([D - d_r/2, D + d_r/2], [H, H], 'k-', 'LineWidth', 3.0);
        plot(D, H, 'ko', 'MarkerSize', 6, 'MarkerFaceColor', 'k');
        plot([0, D + 0.5], [H, H], ':', 'Color', [0.60, 0.65, 0.72], 'LineWidth', 0.8);
        title(sprintf('%s Shot (D = %.2f m, alpha = %.2f deg)', label, D, best_alpha));
        xlabel('Horizontal Distance x (m)');
        ylabel('Vertical Height y (m)');
        legend(sprintf('Ideal k=0 (v0=%.2f m/s)', best_v_ideal), ...
               sprintf('With drag, comp. (v0=%.2f m/s)', best_v), ...
               sprintf('With drag at v0_id (short %.2f m)', dx_short), ...
               'Rim target', 'Location', 'SouthEast');
        xlim([-0.2, D + 0.55]);
        ylim([1.8, max(sim_real.y_max, sim_id.y_max) + 0.45]);
        grid on;
        box off;
    end
    set(fig, 'PaperPositionMode', 'auto');
end

% ---------- 1. IDEAL MODEL (CARTESIAN KINEMATICS, k = 0) ----------
function v0 = ideal_v0(alpha_deg, D, g, dh)
    alpha = deg2rad(alpha_deg);
    denom = D * tan(alpha) - dh;
    if denom <= 0
        v0 = [];
        return;
    end
    v0 = (D / cos(alpha)) * sqrt(g / (2.0 * denom));
end

% ---------- 2. REAL MODEL (RK4 ODE & WORK-ENERGY INTEGRAL) ----------
function ds = derivs(s, k, g)
    vx = s(3);
    vy = s(4);
    speed = hypot(vx, vy);
    ds = [vx; vy; -k * speed * vx; -g - k * speed * vy];
end

function s_new = rk4_step(s, dt, k, g)
    k1 = derivs(s, k, g);
    k2 = derivs(s + 0.5 * dt * k1, k, g);
    k3 = derivs(s + 0.5 * dt * k2, k, g);
    k4 = derivs(s + dt * k3, k, g);
    s_new = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
end

function sim = simulate(alpha_deg, v0, h0, H, k, b, m, g, dt)
    alpha = deg2rad(alpha_deg);
    s = [0.0; h0; v0 * cos(alpha); v0 * sin(alpha)];
    max_steps = 20000;
    path_x = zeros(1, max_steps + 1);
    path_y = zeros(1, max_steps + 1);
    path_x(1) = s(1);
    path_y(1) = s(2);

    t = 0.0;
    y_max = h0;
    drag_int = 0.0;

    sim = struct('x_c', -1.0, 'path_x', s(1), 'path_y', s(2), 'tf', 0.0, ...
                 'theta_D', 0.0, 'y_max', h0, 'U_drag', 0.0, 'dE_lost', 0.0);

    for step = 1:max_steps
        s_new = rk4_step(s, dt, k, g);
        v1 = hypot(s(3), s(4));
        v2 = hypot(s_new(3), s_new(4));
        if s_new(2) > y_max
            y_max = s_new(2);
        end

        % Descending crossing of rim plane y = H
        if s(4) < 0.0 && s(2) >= H && s_new(2) < H
            f = (s(2) - H) / (s(2) - s_new(2));
            sf = s + f * (s_new - s);
            vf = hypot(sf(3), sf(4));
            drag_int = drag_int + 0.5 * (v1^3 + vf^3) * (f * dt);

            path_x(step + 1) = sf(1);
            path_y(step + 1) = H;
            sim.x_c     = sf(1);
            sim.path_x  = path_x(1:(step + 1));
            sim.path_y  = path_y(1:(step + 1));
            sim.tf      = t + f * dt;
            sim.theta_D = atan2d(-sf(4), sf(3));
            sim.y_max   = y_max;
            sim.U_drag  = -b * drag_int;
            sim.dE_lost = 0.5 * m * (v0^2 - vf^2) - m * g * (H - h0);
            return;
        end

        path_x(step + 1) = s_new(1);
        path_y(step + 1) = s_new(2);

        if s_new(2) < H && s_new(4) < 0.0
            sim.path_x = path_x(1:(step + 1));
            sim.path_y = path_y(1:(step + 1));
            return;
        end

        drag_int = drag_int + 0.5 * (v1^3 + v2^3) * dt;
        s = s_new;
        t = t + dt;
    end
end

function v0_opt = solve_v0(alpha_deg, D, g, dh, h0, H, k, b, m, dt)
    lo = sqrt(2.0 * g * dh) / sind(alpha_deg) + 0.02;
    hi = 25.0;
    sim_hi = simulate(alpha_deg, hi, h0, H, k, b, m, g, dt);
    if sim_hi.x_c < D
        v0_opt = [];
        return;
    end

    for iter = 1:45
        mid = 0.5 * (lo + hi);
        sim_mid = simulate(alpha_deg, mid, h0, H, k, b, m, g, dt);
        if sim_mid.x_c > D
            hi = mid;
        else
            lo = mid;
        end
    end
    v0_opt = 0.5 * (lo + hi);
end
