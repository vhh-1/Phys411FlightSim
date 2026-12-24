import numpy as np

g = 32.174


class Plane3D:
    def __init__(self, plane_type="A-4D"):
        # State Vector (12-DOF):
        # [u, v, w, p, q, r, x, y, h, phi, theta, psi]
        # Velocities in ft/s, angular rates in rad/s, positions in ft, Euler angles in rad
        self.state = np.array([
            450.0, 0.0, 0.0,   # u, v, w
            0.0, 0.0, 0.0,     # p, q, r
            0.0, 0.0, 500.0,   # x, y, h
            0.0, 0.0, 0.0,     # phi, theta, psi
        ])
        self.gear = False
        self.gear_height = 0.0

        # A-4D mass & geometry properties (matches plane_physics.py / Nelson Appendix B)
        self.m = 17578 / g      # mass (slugs)
        self.Ix = 8090.0        # Roll moment of inertia (slug*ft^2)
        self.Iy = 25900.0       # Pitch moment of inertia (slug*ft^2)
        self.Iz = 29200.0       # Yaw moment of inertia (slug*ft^2)
        self.Ixz = 1300.0       # Product of inertia (slug*ft^2)
        self.S = 260.0          # Wing area (ft^2)
        self.c_bar = 10.8       # Mean aerodynamic chord (ft)
        self.b = 27.5           # Wing span (ft)

        # Inertia constants c1..c9 (ModernSimEquations.pdf, Eq. 7, p. 5)
        gamma = self.Ix * self.Iz - self.Ixz**2
        self.c1 = ((self.Iy - self.Iz) * self.Iz - self.Ixz**2) / gamma
        self.c2 = ((self.Ix - self.Iy + self.Iz) * self.Ixz) / gamma
        self.c3 = self.Iz / gamma
        self.c4 = self.Ixz / gamma
        self.c5 = (self.Iz - self.Ix) / self.Iy
        self.c6 = self.Ixz / self.Iy
        self.c7 = 1.0 / self.Iy
        self.c8 = (self.Ix * (self.Ix - self.Iy) + self.Ixz**2) / gamma
        self.c9 = self.Ix / gamma

        # Control surface limits (rad)
        self.delta_e_min = np.radians(-25)
        self.delta_e_max = np.radians(15)
        self.delta_a_min = np.radians(-20)
        self.delta_a_max = np.radians(20)
        self.delta_r_min = np.radians(-25)
        self.delta_r_max = np.radians(25)

        # Aerodynamic Derivatives (Nelson Table B.3, A-4D, p. 404 / PDF p. 415)
        # Indexed at M = 0.4 (sea level) and M = 0.8 (35,000 ft)
        self._mach_table = np.array([0.4, 0.8])
        self._aero_table = {
            # Longitudinal
            "CL0": (0.28, 0.30),
            "CD0": (0.03, 0.038),
            "CL_alpha": (3.45, 4.0),
            "CD_alpha": (0.30, 0.56),
            "Cm_alpha": (-0.38, -0.41),
            "CL_alpha_dot": (0.72, 1.12),
            "Cm_alpha_dot": (-1.1, -1.65),
            "Cmq": (-3.6, -4.3),
            "CL_de": (0.36, 0.40),
            "Cm_de": (-0.50, -0.60),
            # Lateral / Directional
            "CY_beta": (-0.98, -1.04),
            "Cl_beta": (-0.12, -0.14),
            "Cn_beta": (0.25, 0.27),
            "Cl_p": (-0.26, -0.24),
            "Cn_p": (0.022, 0.029),
            "Cl_r": (0.14, 0.17),
            "Cn_r": (-0.35, -0.39),
            "Cl_da": (0.08, 0.072),
            "Cn_da": (0.06, 0.04),
            "CY_dr": (0.17, 0.17),
            "Cl_dr": (-0.105, -0.105),
            "Cn_dr": (0.032, 0.032),
        }
        self.Cm0 = 0.0
        self.CD_de = 0.0
        self.type = plane_type

    # Easy access state properties
    @property
    def u(self): return self.state[0]
    @property
    def v(self): return self.state[1]
    @property
    def w(self): return self.state[2]
    @property
    def p(self): return self.state[3]
    @property
    def q(self): return self.state[4]
    @property
    def r(self): return self.state[5]
    @property
    def x(self): return self.state[6]
    @property
    def y(self): return self.state[7]
    @property
    def h(self): return self.state[8]
    @property
    def phi(self): return self.state[9]
    @property
    def theta(self): return self.state[10]
    @property
    def psi(self): return self.state[11]

    def aero_derivatives(self, mach):
        """Linearly interpolate A-4D longitudinal and lateral derivatives (Nelson Table B.3)."""
        m_low, m_high = self._mach_table
        frac = float(np.clip((mach - m_low) / (m_high - m_low), 0.0, 1.0))
        return {
            name: lo + frac * (hi - lo)
            for name, (lo, hi) in self._aero_table.items()
        }

    def _clamp_controls(self, delta_e, delta_a, delta_r):
        delta_e = float(np.clip(delta_e, self.delta_e_min, self.delta_e_max))
        delta_a = float(np.clip(delta_a, self.delta_a_min, self.delta_a_max))
        delta_r = float(np.clip(delta_r, self.delta_r_min, self.delta_r_max))
        return delta_e, delta_a, delta_r

    def derivatives(self, s, delta_e, delta_a, delta_r, thrust, brakes=False):
        u, v, w, p, q, r, x, y, h, phi, theta, psi = s
        delta_e, delta_a, delta_r = self._clamp_controls(delta_e, delta_a, delta_r)

        # Air-data (ModernSimEquations.pdf, Eq. 3 & Eq. 12)
        Vt = max(np.sqrt(u**2 + v**2 + w**2), 1.0)
        alpha = np.arctan2(w, u)
        beta = np.arcsin(np.clip(v / Vt, -1.0, 1.0))
        rho, mach_number, q_bar = calc_atmosphere(h, Vt)

        ad = self.aero_derivatives(mach_number)

        # Non-dimensional angular rates
        p_hat = (self.b * p) / (2.0 * Vt)
        q_hat = (self.c_bar * q) / (2.0 * Vt)
        r_hat = (self.b * r) / (2.0 * Vt)

        # Base longitudinal coefficients (before alpha_dot)
        CL_base = ad["CL0"] + ad["CL_alpha"] * alpha + ad["CL_de"] * delta_e
        CD = ad["CD0"] + (0.02 * self.gear) + ad["CD_alpha"] * abs(alpha) + self.CD_de * delta_e
        Cm_base = self.Cm0 + ad["Cm_alpha"] * alpha + ad["Cmq"] * q_hat + ad["Cm_de"] * delta_e

        # Lateral / directional coefficients (Nelson Table B.3)
        CY = ad["CY_beta"] * beta + ad["CY_dr"] * delta_r
        Cl = ad["Cl_beta"] * beta + ad["Cl_p"] * p_hat + ad["Cl_r"] * r_hat + ad["Cl_da"] * delta_a + ad["Cl_dr"] * delta_r
        Cn = ad["Cn_beta"] * beta + ad["Cn_p"] * p_hat + ad["Cn_r"] * r_hat + ad["Cn_da"] * delta_a + ad["Cn_dr"] * delta_r

        # Estimate alpha_dot from base translational accelerations (ModernSimEquations Eq. 5)
        CX_base = CL_base * np.sin(alpha) - CD * np.cos(alpha)
        CZ_base = -CL_base * np.cos(alpha) - CD * np.sin(alpha)
        u_dot_base = r * v - q * w - g * np.sin(theta) + (q_bar * self.S * CX_base + thrust) / self.m
        w_dot_base = q * u - p * v + g * np.cos(theta) * np.cos(phi) + (q_bar * self.S * CZ_base) / self.m
        alpha_dot = (u * w_dot_base - w * u_dot_base) / max(u**2 + w**2, 1.0)
        alpha_dot_hat = (self.c_bar * alpha_dot) / (2.0 * Vt)

        CL = CL_base + ad["CL_alpha_dot"] * alpha_dot_hat
        Cm = Cm_base + ad["Cm_alpha_dot"] * alpha_dot_hat

        # Resolve Wind (L, D) into Body axes (CX, CZ)
        CX = CL * np.sin(alpha) - CD * np.cos(alpha)
        CZ = -CL * np.cos(alpha) - CD * np.sin(alpha)

        # Ground friction & normal force (adapted from plane_physics.py)
        friction_x = 0.0
        friction_y = 0.0
        friction_z = 0.0
        normal_x = 0.0
        normal_y = 0.0
        normal_z = 0.0
        if h <= self.gear * self.gear_height:
            ground_speed = np.sqrt(u**2 + v**2)
            z_lift = q_bar * self.S * CZ
            normal_force = max(self.m * g + z_lift, 0.0)
            if self.gear:
                mu_ground = 1.0 if (thrust == 0 or brakes) else 0.2
            else:
                mu_ground = 0.6

            if ground_speed > 1e-2:
                # Oppose horizontal body velocity (u, v) on the runway
                friction = mu_ground * normal_force
                friction_x = -friction * (u / ground_speed)
                friction_y = -friction * (v / ground_speed)

            normal_x = normal_force * np.sin(theta)
            normal_y = -normal_force * np.cos(theta) * np.sin(phi)
            normal_z = -normal_force * np.cos(theta) * np.cos(phi)

        # Translational equations (ModernSimEquations.pdf, Eq. 1)
        u_dot = r * v - q * w - g * np.sin(theta) + (q_bar * self.S * CX + thrust + friction_x + normal_x) / self.m
        v_dot = p * w - r * u + g * np.cos(theta) * np.sin(phi) + (q_bar * self.S * CY + friction_y + normal_y) / self.m
        w_dot = q * u - p * v + g * np.cos(theta) * np.cos(phi) + (q_bar * self.S * CZ + friction_z + normal_z) / self.m

        # Rotational equations (ModernSimEquations.pdf, Eq. 6)
        L_mom = q_bar * self.S * self.b * Cl
        M_mom = q_bar * self.S * self.c_bar * Cm
        N_mom = q_bar * self.S * self.b * Cn

        p_dot = (self.c1 * r + self.c2 * p) * q + self.c3 * L_mom + self.c4 * N_mom
        q_dot = self.c5 * p * r - self.c6 * (p**2 - r**2) + self.c7 * M_mom
        r_dot = (self.c8 * p - self.c2 * r) * q + self.c4 * L_mom + self.c9 * N_mom

        # Euler angle kinematics (ModernSimEquations.pdf, Eq. 8)
        # Guard cos(theta) near +/-90 deg as noted on p. 5
        cos_th = np.cos(theta)
        if abs(cos_th) < 1e-4:
            cos_th = 1e-4 if cos_th >= 0 else -1e-4
        tan_th = np.sin(theta) / cos_th
        sin_phi, cos_phi = np.sin(phi), np.cos(phi)

        phi_dot = p + tan_th * (q * sin_phi + r * cos_phi)
        theta_dot = q * cos_phi - r * sin_phi
        psi_dot = (q * sin_phi + r * cos_phi) / cos_th

        # Navigation equations (ModernSimEquations.pdf, Eq. 9)
        cos_psi, sin_psi = np.cos(psi), np.sin(psi)
        sin_th = np.sin(theta)
        x_dot = (
            u * cos_psi * cos_th
            + v * (cos_psi * sin_th * sin_phi - sin_psi * cos_phi)
            + w * (cos_psi * sin_th * cos_phi + sin_psi * sin_phi)
        )
        y_dot = (
            u * sin_psi * cos_th
            + v * (sin_psi * sin_th * sin_phi + cos_psi * cos_phi)
            + w * (sin_psi * sin_th * cos_phi - cos_psi * sin_phi)
        )
        h_dot = u * sin_th - v * cos_th * sin_phi - w * cos_th * cos_phi

        # Ground contact damping
        if h <= self.gear * self.gear_height:
            if h_dot < 0:
                h_dot = 0.0
            if w_dot > 0:
                w_dot = 0.0
            phi_dot *= 0.2
            theta_dot *= 0.2

        return np.array([
            u_dot, v_dot, w_dot,
            p_dot, q_dot, r_dot,
            x_dot, y_dot, h_dot,
            phi_dot, theta_dot, psi_dot,
        ])

    def update(self, delta_e, delta_a, delta_r, thrust, dt, brakes=False):
        delta_e, delta_a, delta_r = self._clamp_controls(delta_e, delta_a, delta_r)

        k1 = self.derivatives(self.state, delta_e, delta_a, delta_r, thrust, brakes)
        k2 = self.derivatives(self.state + 0.5 * dt * k1, delta_e, delta_a, delta_r, thrust, brakes)
        k3 = self.derivatives(self.state + 0.5 * dt * k2, delta_e, delta_a, delta_r, thrust, brakes)
        k4 = self.derivatives(self.state + dt * k3, delta_e, delta_a, delta_r, thrust, brakes)

        self.state = self.state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        # Ground clamp
        if self.h <= self.gear_height * self.gear:
            self.state[8] = self.gear_height * self.gear
            if self.w > 0:
                self.state[2] = 0.0
            self.state[9] = np.clip(self.state[9], np.radians(-7), np.radians(7))
            self.state[10] = np.clip(self.state[10], np.radians(-7), np.radians(7))

        # Wrap Euler angles
        for idx in (9, 10, 11):
            while self.state[idx] > np.pi:
                self.state[idx] -= 2.0 * np.pi
            while self.state[idx] < -np.pi:
                self.state[idx] += 2.0 * np.pi

        return delta_e, delta_a, delta_r


# Based on height and speed, calculates atmospheric properties (ModernSimEquations.pdf, Eq. 12)
def calc_atmosphere(h, v):
    temp_factor = 1.0 - (0.703e-5) * h
    rho = 0.002377 * (temp_factor**4.14)
    if h < 35000:
        mach_number = v / np.sqrt(1.4 * 1716.3 * 519 * temp_factor)
    else:
        mach_number = v / np.sqrt(1.4 * 1716.3 * 390)
    dyn_press = 0.5 * rho * (v**2)
    return rho, mach_number, dyn_press


if __name__ == "__main__":
    bird = Plane3D("A-4D")
    print(f"{'Time (s)':>8} | {'Speed (ft/s)':>12} | {'Roll (deg)':>10} | {'Pitch (deg)':>11} | {'Yaw (deg)':>9} | {'Alt (ft)':>8}")
    print("-" * 74)
    thrust = 4000.0
    dt = 0.05
    for step in range(120):
        t = step * dt
        delta_a = np.radians(5) if 1.0 <= t < 2.0 else 0.0
        delta_e = np.radians(-3) if t >= 2.0 else 0.0
        bird.update(delta_e, delta_a, 0.0, thrust, dt)
        if step % 10 == 0:
            speed = np.sqrt(bird.u**2 + bird.v**2 + bird.w**2)
            print(
                f"{t:8.2f} | {speed:12.2f} | {np.degrees(bird.phi):10.2f} |"
                f" {np.degrees(bird.theta):11.2f} | {np.degrees(bird.psi):9.2f} | {bird.h:8.2f}"
            )
