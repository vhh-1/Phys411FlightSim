# from matplotlib import pyplot as plt
import numpy as np
# import pandas
# import scipy
# import h5py

g = 32.174

class Plane:
    def __init__(self, plane_type):
        # Current State Vector: [u(body x speed), w(body h speed), q(theta speed), x, h,theta]
        self.state = np.array([450.0, 0.0, 0.0, 500.0, 500.0, 0])
        self.gear=False
        self.gear_height=0

        # A4 values
        self.m = 17578 / g  # mass
        self.Iy = 25900  # Pitch moment of inertia (slug*ft^2)
        self.S = 260  # Wing area (ft^2)
        self.c_bar = 10.8  # Mean aerodynamic chord (ft)
        
        self.delta_e_min=np.radians(-25)
        self.delta_e_max=np.radians(15)

        # Aerodynamic Derivatives (Nelson Table B.3, A-4D, M=0.4, Sea Level)
        self.CL0, self.CL_alpha, self.CL_alpha_dot, self.CL_de = 0.28, 3.45, 0.72, 0.36
        self.CD0, self.CD_alpha, self.CD_de = 0.03, 0.3, 0
        # self.CD0, self.k = 0.03, 0.054
        self.Cm0, self.Cm_alpha, self.Cm_alpha_dot, self.Cmq, self.Cm_de = 0.0, -0.38, -1.1, -3.6, -0.5

        self.type = plane_type
        # self.c=plane_properties["plane_type"] #will be an array with all the constants

    # Easy access state
    @property
    def u(self):
        return self.state[0]

    @property
    def w(self):
        return self.state[1]

    @property
    def q(self):
        return self.state[2]

    @property
    def x(self):
        return self.state[3]

    @property
    def h(self):
        return self.state[4]

    @property
    def theta(self):
        return self.state[5]

    def derivatives(self, s, delta_e, thrust):
        u, w, q, x, h, theta = s
        delta_e = max(self.delta_e_min, min(self.delta_e_max, delta_e))

        # Air-data
        Vt = max(np.sqrt(u**2 + w**2), 1.0)  # Guard against /0
        alpha = np.arctan2(w, u)
        rho, mach_number, q_bar = calc_atmosphere(h, Vt)

        # Aero coefficients (base, before alpha_dot)
        q_hat = (self.c_bar * q) / (2.0 * Vt)
        CL_base = self.CL0 + self.CL_alpha * alpha + self.CL_de * delta_e
        CD = (
            self.CD0 + (0.02 * self.gear) + self.CD_alpha * abs(alpha) + self.CD_de * delta_e
        )  # linear drag doesnt work, it needs to be an even func
        # CD = self.CD0 + self.k * (CL**2)
        Cm_base = self.Cm0 + self.Cm_alpha * alpha + self.Cmq * q_hat + self.Cm_de * delta_e

        # Estimate alpha_dot from base translational accelerations (ModernSimEquations Eq. 5)
        CX_base = CL_base * np.sin(alpha) - CD * np.cos(alpha)
        CZ_base = -CL_base * np.cos(alpha) - CD * np.sin(alpha)
        u_dot_base = -q * w - g * np.sin(theta) + (q_bar * self.S * CX_base + thrust) / self.m
        w_dot_base = q * u + g * np.cos(theta) + (q_bar * self.S * CZ_base) / self.m
        alpha_dot = (u * w_dot_base - w * u_dot_base) / (Vt**2)
        alpha_dot_hat = (self.c_bar * alpha_dot) / (2.0 * Vt)

        CL = CL_base + self.CL_alpha_dot * alpha_dot_hat
        Cm = Cm_base + self.Cm_alpha_dot * alpha_dot_hat

        # Resolve Wind (L, D) into Body axes (CX, CZ)
        CX = CL * np.sin(alpha) - CD * np.cos(alpha)
        CZ = -CL * np.cos(alpha) - CD * np.sin(alpha)

        # State derivatives
        x_dot = u * np.cos(theta) + w * np.sin(theta)
        h_dot = u * np.sin(theta) - w * np.cos(theta)

        friction=0
        friction_x=0
        friction_z=0
        normal_x=0
        normal_z=0
        if h<=self.gear*self.gear_height and abs(x_dot)>1e-2:
            z_lift=q_bar * self.S * CZ
            normal_force=max(self.m*g+z_lift,0)
            if self.gear:
                mu_ground=.2
                if thrust==0:mu_ground=1  
            else: mu_ground=.6
            friction=-(mu_ground*normal_force)*(np.sign(x_dot))
            friction_x=friction*(np.cos(theta))
            friction_z=friction*(np.sin(theta))

            normal_x=normal_force*(np.sin(theta))
            normal_z=normal_force*(np.cos(theta))
            

        u_dot = -q * w - g * np.sin(theta) + (q_bar * self.S * CX + thrust+friction_x+normal_x) / self.m
        w_dot = q * u + g * np.cos(theta) + (q_bar * self.S * CZ+friction_z+normal_z) / self.m
        q_dot = (q_bar * self.S * self.c_bar * Cm) / self.Iy
        theta_dot = q
        
        if h<=self.gear*self.gear_height:
            if h_dot<0:h_dot=0
            if w_dot>0:w_dot=0
            theta_dot*=.2

        return np.array([u_dot, w_dot, q_dot, x_dot, h_dot, theta_dot])

    def update(self, delta_e, thrust, dt):
        
        delta_e = max(self.delta_e_min, min(self.delta_e_max, delta_e))
        
        k1 = self.derivatives(self.state, delta_e, thrust)
        k2 = self.derivatives(self.state + 0.5 * dt * k1, delta_e, thrust)
        k3 = self.derivatives(self.state + 0.5 * dt * k2, delta_e, thrust)
        k4 = self.derivatives(self.state + dt * k3, delta_e, thrust)

        # Update internal state vector
        self.state = self.state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if self.h <= self.gear_height*self.gear:
            self.state[4] = self.gear_height*self.gear  
            if self.w>0:self.state[1] = 0  # vertical speed =0
            if self.theta >= np.radians(7):
                self.state[5]=np.radians(7) 
                if self.state[2] > 0:
                    self.state[2] = 0.0 
            if self.theta <= np.radians(-7):
                self.state[5]=np.radians(-7) 
                if self.state[2] < 0:
                    self.state[2] = 0.0 
        if self.theta >= 2*np.pi:
            self.state[5]-= 2*np.pi  
        if self.theta <= -2*np.pi:
            self.state[5]+= 2*np.pi
        return delta_e
    def print_pos(self):
        print(f"X: {self.x:.2f}, H: {self.h:.2f}, theta: {self.theta:.2f}")


# Based on height and speed, calculates atmospheric properties
def calc_atmosphere(h, v):
    temp_factor = 1 - (0.703e-5) * h
    rho = 0.002377 * (temp_factor**4.14)
    if h < 35000:
        mach_number = v / np.sqrt(1.4 * 1716.3 * 519 * temp_factor)
    else:
        mach_number = v / np.sqrt(1.4 * 1716.3 * 390)
    dyn_press = 0.5 * rho * (v**2)
    return rho, mach_number, dyn_press


if __name__ == "__main__":
    bird = Plane("bird")
    print(
        f"{'Time (s)':>8} | {'Speed (ft/s)':>12} | {'Pitch (deg)':>11} |"
        f" {'Alt (ft)':>8}"
    )
    print("-" * 62)
    thrust = 4000.0  # lbf (~cruise thrust)
    dt = 0.05  # 20 Hz time step

    for step in range(120):  # Run 6 seconds
        t = step * dt
        # Command: at t = 2.0s, pull back stick (delta_e = -3 deg = -0.052 rad)
        delta_e = np.radians(20) if t >= 2.0 else 0.0
        bird.update(delta_e, thrust, dt)
        if step % 10 == 0:  # Print every 0.5s
            speed = np.sqrt(bird.u**2 + bird.w**2)
            theta_deg = np.degrees(bird.theta)
            print(f"{t:8.2f} | {speed:11.2f} | {theta_deg:11.2f} |" f" {bird.h:8.2f}")
