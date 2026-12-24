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
    draw_ground_grid(screen, bird)
    pygame.draw.line(screen, (255, 255, 255), p1, p2, 3)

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
        f"Throttle: {throttle:.0f}% | Gear: {bird.gear}",
    ]
    for i, text in enumerate(lines):
        surf = font.render(text, True, (255, 255, 255))
        screen.blit(surf, (30, 30 + 38 * i))

    pygame.display.flip()
    clock.tick(ticks)

pygame.quit()
