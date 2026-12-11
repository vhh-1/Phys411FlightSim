# from matplotlib import pyplot as plt
import numpy as np

# import pandas
import pygame
import random

# import scipy
# import h5py
import plane_physics as phys

pygame.init()
WINDOW_SCALE = 2
SCREEN_WIDTH = 800 * WINDOW_SCALE
SCREEN_HEIGHT = 600 * WINDOW_SCALE
SCALE_FACTOR = 1  # 10ft/px
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
font = pygame.font.Font(None, 48)
pygame.display.set_caption("Test")
clock = pygame.time.Clock()
running = True

# create plane
gd_pic = pygame.image.load("img/a4d_gear_down.png").convert_alpha()
gu_pic = pygame.image.load("img/a4d_gear_up.png").convert_alpha()
cloud_pic= pygame.image.load("img/cloud3d.png").convert_alpha()
plane_width, plane_height, plane_height_with_gear = (
    104 * WINDOW_SCALE,
    34 * WINDOW_SCALE,
    42 * WINDOW_SCALE,
)
plane_surf_up = pygame.transform.scale(gu_pic, (plane_width, plane_height))
plane_surf_down = pygame.transform.scale(gd_pic, (plane_width, plane_height_with_gear))
plane_surf = plane_surf_up


bird = phys.Plane("bird")
# bird.state[0]=0
# bird.state[4]=142000
bird.gear_height = (plane_height_with_gear - plane_height) * SCALE_FACTOR - 5
# init properties
pos = [SCREEN_WIDTH / 2, SCREEN_HEIGHT / 2]
angle = 0
throttle = 50

clouds = [
    (
        random.randint(0, 10000),
        random.randint(800, 15000),
        random.randint(120, 300),
    )
    for _ in range(400)
]


# time and logging setup
ticks = 60
dt = 1 / ticks  # 20 Hz time step
t = 0
step = 0
print(
    f"{'XSpeed (ft/s)':>12} | {'ZSpeed (ft/s)':>12} | {'Alt (ft)':>8} | {'Pitch (deg)':>11} | {'EVAng (deg)':>11} | {'Throttle':>8}"
)
print("-" * 81)
# Game Loop
while running:
    # add time
    t += dt
    step += 1
    # Get Inputs
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYUP:
            if event.key == pygame.K_SPACE:
                if bird.gear:
                    bird.gear = False
                else:
                    bird.gear = True
    keys = pygame.key.get_pressed()
    if keys[pygame.K_LEFT] or keys[pygame.K_q]:
        angle -= 0.01
    if keys[pygame.K_RIGHT] or keys[pygame.K_e]:
        angle += 0.01
    if keys[pygame.K_DOWN] or keys[pygame.K_s]:
        throttle -= 2
    if keys[pygame.K_UP] or keys[pygame.K_w]:
        throttle += 2

    # control and calc inputs
    angle = max(bird.delta_e_min, min(bird.delta_e_max, angle))
    if throttle > 100:
        throttle = 100
    if throttle < 0:
        throttle = 0
    thrust = 90 * throttle

    # update physics
    bird.update(angle, thrust, dt)

    # Get and Display Values
    theta_deg = np.degrees(bird.theta)
    alpha = np.arctan2(bird.w, bird.u)
    ground_speed = bird.u * np.cos(bird.theta) + bird.w * np.sin(bird.theta)
    vertical_speed = bird.u * np.sin(bird.theta) - bird.w * np.cos(bird.theta)
    if step % (10) == 0:
        speed = np.sqrt(bird.u**2 + bird.w**2)
        print(
            f"{ground_speed:12.2f} | {vertical_speed:12.2f} | {bird.h-bird.gear*bird.gear_height:8.2f} | {theta_deg:11.2f} | {np.degrees(angle):11.2f} | {throttle:8.0f}"
        )

    if bird.gear:
        plane_surf = plane_surf_down
    else:
        plane_surf = plane_surf_up
    rotated_surface = pygame.transform.rotate(plane_surf, theta_deg)
    rotated_rect = rotated_surface.get_rect(center=pos)

    # 4. Draw Background

    # Color Changing Sky
    sky_blue = max(40, min(235, int(235 - bird.h * 0.05)))
    screen.fill((20, 20, sky_blue))

    # draw ground
    ground_y = (
        SCREEN_HEIGHT / 2 + (plane_height / 2) + (bird.h) / SCALE_FACTOR
    )  # 0 is at the top
    if ground_y < SCREEN_HEIGHT:
        pygame.draw.rect(
            screen,
            "forestgreen",
            (0, ground_y, SCREEN_WIDTH, SCREEN_HEIGHT - ground_y),
        )
    #draw Clouds
    
    for cx,ch,size in clouds:
        PERIOD = 10000 
        dx = (cx - bird.x + PERIOD / 2) % PERIOD - PERIOD / 2
        sx = pos[0] + dx / SCALE_FACTOR 
        sy = pos[1] + (bird.h - ch) / SCALE_FACTOR
        if -300 < sx < SCREEN_WIDTH + 300 and -200 < sy < SCREEN_HEIGHT + 200: 
            cloud_surf=pygame.transform.scale_by(cloud_pic,size/200)
            screen.blit(cloud_surf,cloud_surf.get_rect(center=[sx,sy]))
    # Moving markers on the ground every 150px
    offset_x = -(bird.x / SCALE_FACTOR) % 150
    for x in range(int(offset_x), SCREEN_WIDTH, 150):
        pygame.draw.line(screen, "white", (x, ground_y), (x, ground_y + 15), 3)
        
    tail_pivot = np.array([-plane_width * 0.34, plane_height * 0.08])
    ev_len = 18 * WINDOW_SCALE
    ev_half_thick = 3 * WINDOW_SCALE

    tri_local = np.array([
        [0.0, 0.0],
        [-ev_len, -ev_half_thick],
        [-ev_len, ev_half_thick],
    ])

    #rotation matricies
    c_ev, s_ev = np.cos(-angle), np.sin(-angle)
    R_ev = np.array([[c_ev, -s_ev], [s_ev, c_ev]])
    tri_plane = (tri_local @ R_ev.T) + tail_pivot

    c_th, s_th = np.cos(-bird.theta), np.sin(-bird.theta)
    R_th = np.array([[c_th, -s_th], [s_th, c_th]])
    tri_screen = (tri_plane @ R_th.T) + np.array(pos)

    screen.blit(rotated_surface, rotated_rect)
    pygame.draw.polygon(screen, (255, 255, 255), tri_screen.tolist())
    if abs(ground_speed) < 0.1:
        ground_speed = 0
    if abs(vertical_speed) < 0.1:
        vertical_speed = 0
    # Add Text
    gs_text = font.render(
        f"Ground Speed: {ground_speed:.0f}ft/s", True, (255, 255, 255)
    )
    vs_text = font.render(f"Vertical: {vertical_speed:.0f}ft/s", True, (255, 255, 255))
    height_text = font.render(
        f"Height: {bird.h-bird.gear*bird.gear_height:.0f}ft", True, (255, 255, 255)
    )
    pitch_text = font.render(f"Pitch: {theta_deg:.0f}deg", True, (255, 255, 255))
    aoa_text = font.render(f"AoA: {np.degrees(alpha):.0f}", True, (255, 255, 255))
    ev_text = font.render(
        f"Elevator Angle: {np.degrees(angle):.0f}deg", True, (255, 255, 255)
    )
    thr_text = font.render(f"Throttle: {throttle:.0f}%", True, (255, 255, 255))
    gear_text = font.render(f"Gear Down: {bird.gear}", True, (255, 255, 255))
    
    coords_text=font.render(f"{bird.x:.0f}, {bird.h:.0f}", True, (255, 255, 255))
    screen.blit(coords_text, (SCREEN_WIDTH-50-coords_text.get_width(), 50))

    text_arr = [
        gs_text,
        vs_text,
        height_text,
        pitch_text,
        aoa_text,
        ev_text,
        thr_text,
        gear_text,
    ]
    for i, text in enumerate(text_arr):
        screen.blit(text, (50, 50 * (i + 1)))
    pygame.display.flip()
    clock.tick(ticks)
pygame.quit()
