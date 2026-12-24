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


def draw_ground_grid(screen, bird):
    """Project a scrolling ground grid (h = 0) in 1st-person view."""
    cx, cy = SCREEN_WIDTH / 2, SCREEN_HEIGHT / 2
    grid_step = 200.0
    extent = 2000.0
    fov = 900.0

    gx0 = np.floor(bird.x / grid_step) * grid_step
    gy0 = np.floor(bird.y / grid_step) * grid_step

    cs, ss = np.cos(-bird.psi), np.sin(-bird.psi)
    cp, sp = np.cos(bird.phi), np.sin(bird.phi)
    ct, st = np.cos(bird.theta), np.sin(bird.theta)

    def project(wx, wy):
        dx = wx - bird.x
        dy = wy - bird.y
        dz = bird.h  # ground is h feet below aircraft (positive down)

        # Rotate into heading-aligned frame, then apply pitch and roll
        fx = dx * cs - dy * ss
        fy = dx * ss + dy * cs
        fz = dz

        fx2 = fx * ct - fz * st
        fz2 = fx * st + fz * ct
        fy2 = fy * cp + fz2 * sp
        fz3 = -fy * sp + fz2 * cp

        if fx2 <= 10.0:
            return None
        return (cx + (fy2 / fx2) * fov, cy + (fz3 / fx2) * fov)

    xs = np.arange(gx0 - extent, gx0 + extent + grid_step, grid_step)
    ys = np.arange(gy0 - extent, gy0 + extent + grid_step, grid_step)
    color = (15, 70, 15)  # Darker grid lines for better contrast

    # Runway strip along y = 0 (x from -1000 to 4000 ft, width 120 ft)
    rwy_corners = [(-1000.0, -60.0), (4000.0, -60.0), (4000.0, 60.0), (-1000.0, 60.0)]
    rwy_pts = [project(rx, ry) for rx, ry in rwy_corners]
    if all(p is not None for p in rwy_pts):
        pygame.draw.polygon(screen, (60, 60, 65), rwy_pts)
        # Dashed centerline
        for rx in range(-800, 3900, 200):
            c1 = project(float(rx), 0.0)
            c2 = project(float(rx + 100), 0.0)
            if c1 and c2:
                pygame.draw.line(screen, (240, 240, 240), c1, c2, 3)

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
        # Runway strip along y = 0 (x from -1000 to 4000 ft, width 120 ft)
    rwy_corners = [(-1000.0, -60.0), (4000.0, -60.0), (4000.0, 60.0), (-1000.0, 60.0)]
    rwy_pts = [project(rx, ry) for rx, ry in rwy_corners]
    if all(p is not None for p in rwy_pts):
        pygame.draw.polygon(screen, (60, 60, 65), rwy_pts)
        # Dashed centerline
        for rx in range(-800, 3900, 200):
            c1 = project(float(rx), 0.0)
            c2 = project(float(rx + 100), 0.0)
            if c1 and c2:
                pygame.draw.line(screen, (240, 240, 240), c1, c2, 3)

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
    draw_ground_grid(screen, bird)
    pygame.draw.line(screen, (255, 255, 255), p1, p2, 3)

    # Pitch ladder (every 5 degrees, rotating with roll)
    px_per_deg = 14.0
    for deg in range(-30, 35, 5):
        if deg == 0:
            continue
        off = (np.degrees(theta) - deg) * px_per_deg
        lx, ly = cx + nx * off, cy + ny * off
        half_w = 55 if deg % 10 == 0 else 28
        lp1 = (lx - np.cos(-phi) * half_w, ly - np.sin(-phi) * half_w)
        lp2 = (lx + np.cos(-phi) * half_w, ly + np.sin(-phi) * half_w)
        pygame.draw.line(screen, (220, 255, 220), lp1, lp2, 2)
        if deg % 10 == 0:
            lbl = font.render(f"{deg}", True, (220, 255, 220))
            screen.blit(lbl, (lp2[0] + 6, lp2[1] - 12))

    # Simple bank indicator at top center
    arc_r = 120
    arc_cy = 140
    for deg in (-30, -15, 0, 15, 30):
        ang = np.radians(deg - 90)
        tx = cx + np.cos(ang) * arc_r
        ty = arc_cy + np.sin(ang) * arc_r
        tx2 = cx + np.cos(ang) * (arc_r + 12)
        ty2 = arc_cy + np.sin(ang) * (arc_r + 12)
        pygame.draw.line(screen, (255, 255, 255), (tx, ty), (tx2, ty2), 2)
    b_ang = np.radians(-np.degrees(phi) - 90)
    bx = cx + np.cos(b_ang) * (arc_r - 6)
    by = arc_cy + np.sin(b_ang) * (arc_r - 6)
    pygame.draw.circle(screen, (255, 255, 0), (int(bx), int(by)), 6)

    # Fixed nose crosshair
    pygame.draw.line(screen, (255, 255, 0), (cx - 30, cy), (cx + 30, cy), 3)
    pygame.draw.line(screen, (255, 255, 0), (cx, cy - 15), (cx, cy + 15), 3)


ticks = 60
dt = 1.0 / ticks

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYUP:
            if event.key == pygame.K_SPACE:
                bird.gear = not bird.gear
            elif event.key == pygame.K_r:
                bird = phys.Plane3D("A-4D")
                bird.gear_height = 8.0
                delta_e = delta_a = delta_r = 0.0
                throttle = 50

    keys = pygame.key.get_pressed()
    rate = 0.005
    decay = 0.85

    # Elevator (W/S) - mirrored, smooth ramp-in / ramp-out
    if keys[pygame.K_w]:
        delta_e += rate
    elif keys[pygame.K_s]:
        delta_e -= rate
    else:
        delta_e *= decay
        if abs(delta_e) < 1e-4:
            delta_e = 0.0

    # Ailerons (A/D) - smooth ramp-in / ramp-out
    if keys[pygame.K_a]:
        delta_a -= rate
    elif keys[pygame.K_d]:
        delta_a += rate
    else:
        delta_a *= decay
        if abs(delta_a) < 1e-4:
            delta_a = 0.0

    # Rudder (Q/E) - smooth ramp-in / ramp-out
    if keys[pygame.K_q]:
        delta_r -= rate
    elif keys[pygame.K_e]:
        delta_r += rate
    else:
        delta_r *= decay
        if abs(delta_r) < 1e-4:
            delta_r = 0.0

    # Brakes (B)
    brakes = bool(keys[pygame.K_b])

    # Throttle (Up/Down arrows) - holds position
    if keys[pygame.K_DOWN]:
        throttle -= 2
    if keys[pygame.K_UP]:
        throttle += 2

    throttle = max(0, min(100, throttle))
    thrust = 90 * throttle

    delta_e, delta_a, delta_r = bird.update(delta_e, delta_a, delta_r, thrust, dt, brakes=brakes)

    draw_first_person(screen, bird.phi, bird.theta)

    # HUD readouts
    speed = np.sqrt(bird.u**2 + bird.v**2 + bird.w**2)
    alpha = np.arctan2(bird.w, bird.u)
    beta = np.arcsin(np.clip(bird.v / max(speed, 1.0), -1.0, 1.0))

    lines = [
        f"Airspeed: {speed:.0f} ft/s",
        f"Height: {bird.h - bird.gear * bird.gear_height:.0f} ft",
        f"Roll: {np.degrees(bird.phi):.1f} deg",
        f"Pitch: {np.degrees(bird.theta):.1f} deg",
        f"Yaw: {np.degrees(bird.psi):.1f} deg",
        f"AoA: {np.degrees(alpha):.1f} deg | Sideslip: {np.degrees(beta):.1f} deg",
        f"El: {np.degrees(delta_e):.0f} | Ail: {np.degrees(delta_a):.0f} | Rud: {np.degrees(delta_r):.0f} deg",
        f"Throttle: {throttle:.0f}% | Gear: {bird.gear} | Brakes [B]: {brakes}",
        f"Reset: [R]",
    ]
    for i, text in enumerate(lines):
        surf = font.render(text, True, (255, 255, 255))
        screen.blit(surf, (30, 30 + 38 * i))

    pygame.display.flip()
    clock.tick(ticks)

pygame.quit()
