import numpy as np
import pygame
import plane_physics_3d as phys

pygame.init()
WINDOW_SCALE = 2
SCREEN_WIDTH = 800 * WINDOW_SCALE
SCREEN_HEIGHT = 600 * WINDOW_SCALE
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
font = pygame.font.Font(None, 40)
pygame.display.set_caption("PHYS 411 Flight Sim (3D)")
clock = pygame.time.Clock()
running = True

bird = phys.Plane3D("A-4D")
bird.gear_height = 8.0

# Controls
delta_e = 0.0
delta_a = 0.0
delta_r = 0.0
throttle = 50
view_mode = "3rd"  # Toggle with V: "3rd" (chase) or "1st" (cockpit horizon)

# Simple 3D A-4D wireframe vertices in body axes [x (forward), y (right), z (down)]
PLANE_VERTS = np.array([
    [18.0, 0.0, 0.0],     # 0: nose
    [-16.0, 0.0, 0.0],    # 1: tail
    [2.0, -13.75, 0.0],   # 2: left wingtip
    [2.0, 13.75, 0.0],    # 3: right wingtip
    [-10.0, -13.75, 0.0], # 4: left wing trailing edge
    [-10.0, 13.75, 0.0],  # 5: right wing trailing edge
    [-15.0, -5.0, 0.0],   # 6: left horizontal stab
    [-15.0, 5.0, 0.0],    # 7: right horizontal stab
    [-15.0, 0.0, -6.0],   # 8: vertical tail tip
])
PLANE_EDGES = [
    (0, 1),                 # fuselage
    (0, 2), (2, 4), (4, 1), # left delta wing
    (0, 3), (3, 5), (5, 1), # right delta wing
    (6, 7),                 # horizontal tail
    (1, 8),                 # vertical tail
]


def rotation_body_to_earth(phi, theta, psi):
    cp, sp = np.cos(phi), np.sin(phi)
    ct, st = np.cos(theta), np.sin(theta)
    cs, ss = np.cos(psi), np.sin(psi)
    return np.array([
        [cs * ct, cs * st * sp - ss * cp, cs * st * cp + ss * sp],
        [ss * ct, ss * st * sp + cs * cp, ss * st * cp - cs * sp],
        [-st,     ct * sp,                ct * cp],
    ])


def draw_ground_grid(screen, bird, view_mode):
    """Project a scrolling ground grid (h = 0) so motion and heading are clear."""
    cx, cy = SCREEN_WIDTH / 2, SCREEN_HEIGHT / 2
    grid_step = 200.0
    extent = 2000.0
    fov = 900.0

    # Snap grid origin near aircraft position
    gx0 = np.floor(bird.x / grid_step) * grid_step
    gy0 = np.floor(bird.y / grid_step) * grid_step

    cs, ss = np.cos(-bird.psi), np.sin(-bird.psi)
    cp, sp = np.cos(bird.phi), np.sin(bird.phi)
    ct, st = np.cos(bird.theta), np.sin(bird.theta)

    # In 3rd person, camera sits behind and slightly above the aircraft
    cam_back = 70.0 if view_mode == "3rd" else 0.0
    cam_up = 12.0 if view_mode == "3rd" else 0.0

    def project(wx, wy):
        dx = wx - bird.x
        dy = wy - bird.y
        dz = bird.h  # ground is h feet below aircraft (positive down)

        # Rotate into heading-aligned frame
        fx = dx * cs - dy * ss + cam_back
        fy = dx * ss + dy * cs
        fz = dz + cam_up

        if view_mode == "1st":
            # Apply pitch and roll to camera frame
            fx2 = fx * ct - fz * st
            fz2 = fx * st + fz * ct
            fy2 = fy * cp + fz2 * sp
            fz3 = -fy * sp + fz2 * cp
            fx, fy, fz = fx2, fy2, fz3

        if fx <= 10.0:
            return None
        return (cx + (fy / fx) * fov, cy + (fz / fx) * fov)

    xs = np.arange(gx0 - extent, gx0 + extent + grid_step, grid_step)
    ys = np.arange(gy0 - extent, gy0 + extent + grid_step, grid_step)
    color = (50, 145, 50)

    for wx in xs:
        prev = None
        for wy in ys:
            pt = project(wx, wy)
            if pt and prev:
                if -500 < pt[0] < SCREEN_WIDTH + 500 and -500 < pt[1] < SCREEN_HEIGHT + 500:
                    pygame.draw.line(screen, color, prev, pt, 2)
            prev = pt

    for wy in ys:
        prev = None
        for wx in xs:
            pt = project(wx, wy)
            if pt and prev:
                if -500 < pt[0] < SCREEN_WIDTH + 500 and -500 < pt[1] < SCREEN_HEIGHT + 500:
                    pygame.draw.line(screen, color, prev, pt, 2)
            prev = pt


def draw_first_person(screen, phi, theta):
    cx, cy = SCREEN_WIDTH / 2, SCREEN_HEIGHT / 2
    pitch_px = np.degrees(theta) * 14.0
    diag = np.sqrt(SCREEN_WIDTH**2 + SCREEN_HEIGHT**2)

    # Sky background
    sky_blue = max(40, min(235, int(235 - bird.h * 0.05)))
    screen.fill((20, 20, sky_blue))

    # Rotated ground polygon below the horizon
    dx, dy = np.cos(-phi) * diag, np.sin(-phi) * diag
    nx, ny = -np.sin(-phi), np.cos(-phi)
    hx, hy = cx + nx * pitch_px, cy + ny * pitch_px
    p1 = (hx - dx, hy - dy)
    p2 = (hx + dx, hy + dy)
    p3 = (p2[0] + nx * diag, p2[1] + ny * diag)
    p4 = (p1[0] + nx * diag, p1[1] + ny * diag)
    pygame.draw.polygon(screen, "forestgreen", [p1, p2, p3, p4])
    draw_ground_grid(screen, bird, "1st")
    pygame.draw.line(screen, (255, 255, 255), p1, p2, 3)

    # Fixed nose crosshair
    pygame.draw.line(screen, (255, 255, 0), (cx - 30, cy), (cx + 30, cy), 3)
    pygame.draw.line(screen, (255, 255, 0), (cx, cy - 15), (cx, cy + 15), 3)


def draw_third_person(screen, bird):
    cx, cy = SCREEN_WIDTH / 2, SCREEN_HEIGHT / 2
    sky_blue = max(40, min(235, int(235 - bird.h * 0.05)))
    screen.fill((20, 20, sky_blue))

    # Ground fill and scrolling 3D grid
    horizon_y = cy + 60
    pygame.draw.rect(screen, "forestgreen", (0, horizon_y, SCREEN_WIDTH, SCREEN_HEIGHT - horizon_y))
    draw_ground_grid(screen, bird, "3rd")
    pygame.draw.line(screen, (255, 255, 255), (0, horizon_y), (SCREEN_WIDTH, horizon_y), 2)

    # Rotate body vertices into earth frame, then view from behind/above along heading
    R = rotation_body_to_earth(bird.phi, bird.theta, bird.psi)
    verts_earth = PLANE_VERTS @ R.T

    # Simple chase camera aligned with heading psi (camera sits behind aircraft)
    cs, ss = np.cos(-bird.psi), np.sin(-bird.psi)
    cam_pts = np.zeros_like(verts_earth)
    cam_pts[:, 0] = verts_earth[:, 0] * cs - verts_earth[:, 1] * ss  # depth forward
    cam_pts[:, 1] = verts_earth[:, 0] * ss + verts_earth[:, 1] * cs  # right
    cam_pts[:, 2] = verts_earth[:, 2]                                # down

    cam_dist = 70.0
    fov = 900.0
    proj = []
    for x_fwd, y_right, z_down in cam_pts:
        z = max(cam_dist - x_fwd, 5.0)
        sx = cx + (y_right / z) * fov
        sy = cy + ((z_down - 6.0) / z) * fov
        proj.append((sx, sy))

    for i, j in PLANE_EDGES:
        pygame.draw.line(screen, (255, 255, 255), proj[i], proj[j], 4)
    # Highlight nose
    pygame.draw.circle(screen, (255, 80, 80), (int(proj[0][0]), int(proj[0][1])), 6)


ticks = 60
dt = 1.0 / ticks

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYUP:
            if event.key == pygame.K_SPACE:
                bird.gear = not bird.gear
            elif event.key == pygame.K_v:
                view_mode = "1st" if view_mode == "3rd" else "3rd"

    keys = pygame.key.get_pressed()
    # Elevator (W/S) - mirrored, snaps back to 0 when released
    if keys[pygame.K_w]:
        delta_e += 0.01
    elif keys[pygame.K_s]:
        delta_e -= 0.01
    else:
        delta_e = 0.0

    # Ailerons (A/D) - snaps back to 0 when released
    if keys[pygame.K_a]:
        delta_a -= 0.01
    elif keys[pygame.K_d]:
        delta_a += 0.01
    else:
        delta_a = 0.0

    # Rudder (Q/E) - snaps back to 0 when released
    if keys[pygame.K_q]:
        delta_r -= 0.01
    elif keys[pygame.K_e]:
        delta_r += 0.01
    else:
        delta_r = 0.0

    # Throttle (Up/Down arrows) - holds position
    if keys[pygame.K_DOWN]:
        throttle -= 2
    if keys[pygame.K_UP]:
        throttle += 2

    throttle = max(0, min(100, throttle))
    thrust = 90 * throttle

    delta_e, delta_a, delta_r = bird.update(delta_e, delta_a, delta_r, thrust, dt)

    if view_mode == "3rd":
        draw_third_person(screen, bird)
    else:
        draw_first_person(screen, bird.phi, bird.theta)

    # HUD readouts
    speed = np.sqrt(bird.u**2 + bird.v**2 + bird.w**2)
    alpha = np.arctan2(bird.w, bird.u)
    beta = np.arcsin(np.clip(bird.v / max(speed, 1.0), -1.0, 1.0))

    lines = [
        f"View [V]: {view_mode}",
        f"Airspeed: {speed:.0f} ft/s",
        f"Height: {bird.h - bird.gear * bird.gear_height:.0f} ft",
        f"Roll: {np.degrees(bird.phi):.1f} deg",
        f"Pitch: {np.degrees(bird.theta):.1f} deg",
        f"Yaw: {np.degrees(bird.psi):.1f} deg",
        f"AoA: {np.degrees(alpha):.1f} deg | Sideslip: {np.degrees(beta):.1f} deg",
        f"El: {np.degrees(delta_e):.0f} | Ail: {np.degrees(delta_a):.0f} | Rud: {np.degrees(delta_r):.0f} deg",
        f"Throttle: {throttle:.0f}% | Gear: {bird.gear}",
    ]
    for i, text in enumerate(lines):
        surf = font.render(text, True, (255, 255, 255))
        screen.blit(surf, (30, 30 + 38 * i))

    pygame.display.flip()
    clock.tick(ticks)

pygame.quit()
