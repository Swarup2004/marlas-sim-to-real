"""Show what a gamepad sends (same SDL library cfclient uses). Ctrl+C to stop.

    python hardware/joytest.py
"""
import os
import time

import sdl2  # noqa: E402

sdl2.SDL_SetHint(sdl2.SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, b'1')
sdl2.SDL_Init(sdl2.SDL_INIT_JOYSTICK)
n = sdl2.SDL_NumJoysticks()
print(f'{n} controller(s) found')
if n == 0:
    raise SystemExit('No controller. Is it connected (USB cable, or Bluetooth paired and on)?')

sticks = []
for i in range(n):
    j = sdl2.SDL_JoystickOpen(i)
    sticks.append(j)
    print(f'  [{i}] {sdl2.SDL_JoystickName(j).decode()}: {sdl2.SDL_JoystickNumAxes(j)} axes, '
          f'{sdl2.SDL_JoystickNumButtons(j)} buttons')
print('\nMove the sticks and press buttons...\n')

names = {0: 'left stick X (yaw)', 1: 'left stick Y (THRUST)', 2: 'right stick X (roll)',
         3: 'right stick Y (pitch)'}
last = {}
event = sdl2.SDL_Event()
try:
    while True:
        while sdl2.SDL_PollEvent(event):
            if event.type == sdl2.SDL_JOYAXISMOTION:
                a, v = event.jaxis.axis, event.jaxis.value / 32767
                if abs(v - last.get(a, 0)) > 0.1:
                    last[a] = v
                    print(f'axis {a} = {v:+.2f}   {names.get(a, "")}')
            elif event.type == sdl2.SDL_JOYBUTTONDOWN:
                b = event.jbutton.button
                print(f'button {b} pressed   {"(ARM)" if b == 0 else "(KILL SWITCH)" if b == 1 else ""}')
        time.sleep(0.01)
except KeyboardInterrupt:
    pass
