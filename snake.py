#!/usr/bin/env python3
"""Змейка на curses. Управление: WASD / стрелки, q — выход, p — пауза."""

import curses
import random
import time

SNAKE_BODY = "o"
FOOD_CHAR = "*"
MIN_HEIGHT = 10
MIN_WIDTH = 20

DIRS = {
    curses.KEY_UP: (-1, 0),
    curses.KEY_DOWN: (1, 0),
    curses.KEY_LEFT: (0, -1),
    curses.KEY_RIGHT: (0, 1),
    ord("w"): (-1, 0),
    ord("s"): (1, 0),
    ord("a"): (0, -1),
    ord("d"): (0, 1),
}


def place_food(snake, height, width):
    free = [
        (y, x)
        for y in range(1, height - 1)
        for x in range(1, width - 1)
        if (y, x) not in snake
    ]
    return random.choice(free) if free else None


def draw_frame(win, height, width, score):
    win.erase()
    win.border()
    title = f" Змейка | Счёт: {score} "
    win.addstr(0, 2, title[: width - 4])


def game(stdscr):
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.keypad(True)

    height, width = stdscr.getmaxyx()
    if height < MIN_HEIGHT or width < MIN_WIDTH:
        raise SystemExit(
            f"Терминал слишком мал: нужно минимум {MIN_WIDTH}x{MIN_HEIGHT}"
        )

    mid_y, mid_x = height // 2, width // 2
    snake = [(mid_y, mid_x - i) for i in range(3)]  # голова первая
    direction = (0, 1)  # вправо
    food = place_food(snake, height, width)
    score = 0
    speed = 0.12  # секунд между кадрами
    paused = False

    while True:
        key = stdscr.getch()
        if key in (ord("q"), ord("Q")):
            return score
        if key in (ord("p"), ord("P")):
            paused = not paused
        elif key in DIRS:
            new_dir = DIRS[key]
            # запрет разворота на 180°
            if (new_dir[0], new_dir[1]) != (
                -direction[0],
                -direction[1],
            ):
                direction = new_dir

        if paused:
            stdscr.addstr(height // 2, width // 2 - 3, "ПАУЗА")
            stdscr.refresh()
            time.sleep(0.05)
            continue

        head = (snake[0][0] + direction[0], snake[0][1] + direction[1])

        # столкновение со стеной или собой
        if (
            head[0] <= 0
            or head[0] >= height - 1
            or head[1] <= 0
            or head[1] >= width - 1
            or head in snake
        ):
            return score

        snake.insert(0, head)

        if head == food:
            score += 1
            speed = max(0.05, speed * 0.97)  # ускорение
            food = place_food(snake, height, width)
            if food is None:  # поле заполнено — победа
                return score
        else:
            snake.pop()

        draw_frame(stdscr, height, width, score)
        for y, x in snake:
            stdscr.addch(y, x, SNAKE_BODY)
        stdscr.addch(food[0], food[1], FOOD_CHAR)
        stdscr.refresh()
        time.sleep(speed)


def main():
    try:
        score = curses.wrapper(game)
    except KeyboardInterrupt:
        score = 0
    print(f"Игра окончена. Счёт: {score}")


if __name__ == "__main__":
    main()
