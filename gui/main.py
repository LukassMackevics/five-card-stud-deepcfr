#!/usr/bin/env python3
"""Minimal Five-Card Stud GUI for the thesis project.

Game rules come ONLY from the OpenSpiel FiveCardStudState.
The GUI does not implement poker rules itself.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import secrets
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pygame
import pyspiel

from agents.common import choose_with_rng
from agents.deepcfr import DeepCFRAgent
from agents.hybrid import HybridDeepCFRAgent
from agents.online_refinement import OnlineRefinementConfig
from agents.opponents import RandomAgent


DEFAULT_MODEL = (
    REPO_ROOT
    / "models"
    / "deepcfr_final"
    / "final_policy.pt"
)
DEFAULT_HYBRID_CONFIG = REPO_ROOT / "configs" / "hybrid.json"

DEFAULT_GAME = (
    "five_card_stud("
    "players=2,"
    "ante=1,"
    "first_bet=2,"
    "second_bet=4,"
    "starting_stack=100,"
    "max_raises=3"
    ")"
)

BASE_WIDTH = 1260
BASE_HEIGHT = 860
FPS = 60
MIN_WIDTH = 840
MIN_HEIGHT = 570

TABLE = (18, 92, 55)
TABLE_DARK = (12, 61, 39)
PANEL = (24, 31, 38)
WHITE = (238, 241, 244)
BLACK = (25, 28, 31)
MUTED = (178, 188, 196)
RED = (186, 47, 47)
BUTTON = (55, 65, 74)
BUTTON_HOVER = (72, 86, 97)
BUTTON_DISABLED = (45, 49, 53)
GOLD = (235, 195, 82)

SUIT_SYMBOL = {"c": "♣", "d": "♦", "h": "♥", "s": "♠"}
RED_SUITS = {"d", "h"}


def parse_bracket_value(text: str, key: str, default: str = "") -> str:
    match = re.search(rf"\[{re.escape(key)}=([^\]]*)\]", text)
    return match.group(1) if match else default


def parse_cards(csv_text: str, count: int = 4) -> list[str]:
    if not csv_text:
        return ["--"] * count
    cards = [x.strip() for x in csv_text.split(",")]
    cards += ["--"] * max(0, count - len(cards))
    return cards[:count]


def parse_int_list(csv_text: str, count: int = 2) -> list[int]:
    if not csv_text:
        return [0] * count
    values = []
    for item in csv_text.split(","):
        try:
            values.append(int(item.strip()))
        except ValueError:
            values.append(0)
    values += [0] * max(0, count - len(values))
    return values[:count]


def parse_game_param(game_spec: str, key: str, default: int) -> int:
    match = re.search(rf"{re.escape(key)}\\s*=\\s*(\\d+)", game_spec)
    return int(match.group(1)) if match else default


def parse_observation(state, player: int) -> dict:
    """Read only information legitimately visible to `player`."""
    text = state.observation_string(player)
    return {
        "round": int(parse_bracket_value(text, "Round", "0")),
        "current_player": int(parse_bracket_value(text, "Cur", "-1")),
        "pot": int(parse_bracket_value(text, "Pot", "0")),
        "hidden": parse_bracket_value(text, "Hidden", "--"),
        "own_up": parse_cards(parse_bracket_value(text, "OwnUp", "")),
        "opp_up": parse_cards(parse_bracket_value(text, "OppUp", "")),
        "total_contrib": parse_int_list(
            parse_bracket_value(text, "Contrib", "0,0")
        ),
        "round_contrib": parse_int_list(
            parse_bracket_value(text, "RoundContrib", "0,0")
        ),
        "raises": int(parse_bracket_value(text, "Raises", "0")),
    }


def parse_terminal_cards(state) -> dict[int, list[str]]:
    """Reveal both complete hands only after the game is terminal."""
    if not state.is_terminal():
        return {}
    text = state.to_string()
    result = {}
    for player in (0, 1):
        match = re.search(rf"P{player} .*?cards=\[([^\]]+)\]", text)
        if match:
            result[player] = [x.strip() for x in match.group(1).split(",")]
    return result


def auto_resolve_chance(state, rng: random.Random) -> None:
    while state.is_chance_node():
        outcomes = state.chance_outcomes()
        actions = [a for a, _ in outcomes]
        weights = [p for _, p in outcomes]
        action = rng.choices(actions, weights=weights, k=1)[0]
        state.apply_action(action)


def card_display(card: str) -> tuple[str, bool]:
    if card in ("--", "??", ""):
        return "?", False
    rank, suit = card[0], card[1]
    if rank == "T":
        rank = "10"
    return f"{rank}{SUIT_SYMBOL.get(suit, suit)}", suit in RED_SUITS


def blit_wrapped_text(screen, text, font, color, rect, line_gap: int = 4):
    """Draw text inside rect with simple word wrapping. Returns used height."""
    words = text.split()
    if not words:
        return 0

    lines = []
    current = words[0]
    for word in words[1:]:
        trial = current + " " + word
        if font.size(trial)[0] <= rect.width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)

    y = rect.top
    for line in lines:
        surf = font.render(line, True, color)
        screen.blit(surf, (rect.left, y))
        y += surf.get_height() + line_gap
    return y - rect.top


class Button:
    def __init__(self, rect, label):
        self.base_rect = pygame.Rect(rect)
        self.rect = pygame.Rect(rect)
        self.label = label
        self.enabled = True

    def update_rect(self, rect):
        self.rect = pygame.Rect(rect)

    def draw(self, screen, font, mouse_pos, border_radius=10, border_width=2):
        if not self.enabled:
            bg = BUTTON_DISABLED
        elif self.rect.collidepoint(mouse_pos):
            bg = BUTTON_HOVER
        else:
            bg = BUTTON

        pygame.draw.rect(screen, bg, self.rect, border_radius=border_radius)
        pygame.draw.rect(
            screen,
            WHITE,
            self.rect,
            border_width,
            border_radius=border_radius,
        )
        txt = font.render(self.label, True, WHITE if self.enabled else MUTED)
        screen.blit(txt, txt.get_rect(center=self.rect.center))

    def clicked(self, pos):
        return self.enabled and self.rect.collidepoint(pos)


def draw_card(
    screen,
    rect,
    card,
    hidden=False,
    font=None,
    flip_progress: float | None = None,
):
    """Draw a card, optionally with a simple horizontal flip animation.

    flip_progress:
      None -> static card
      0.0  -> back side, full width
      0.5  -> edge-on
      1.0  -> face side, full width
    """
    base_rect = pygame.Rect(rect)

    if flip_progress is None:
        progress = 1.0
        showing_back = hidden
        scale = 1.0
    else:
        progress = max(0.0, min(1.0, float(flip_progress)))
        showing_back = progress < 0.5

        # Width shrinks to zero at the middle of the flip, then grows again.
        if progress < 0.5:
            scale = 1.0 - progress * 2.0
        else:
            scale = (progress - 0.5) * 2.0

        # Never draw a zero-width rectangle.
        scale = max(scale, 0.04)

    width = max(4, int(base_rect.width * scale))
    rect = pygame.Rect(
        base_rect.centerx - width // 2,
        base_rect.top,
        width,
        base_rect.height,
    )

    # During an animation the first half always shows the card back.
    if showing_back or (hidden and flip_progress is None):
        pygame.draw.rect(screen, PANEL, rect, border_radius=9)
        pygame.draw.rect(screen, WHITE, rect, 2, border_radius=9)
        inner = rect.inflate(-max(4, int(12 * scale)), -12)

        if inner.width > 8:
            pygame.draw.rect(screen, (49, 74, 112), inner, border_radius=6)
            if inner.width > 30:
                for y in range(inner.top + 8, inner.bottom, 12):
                    pygame.draw.line(
                        screen,
                        (83, 108, 150),
                        (inner.left + 6, y),
                        (inner.right - 6, y),
                        2,
                    )
        return

    pygame.draw.rect(screen, WHITE, rect, border_radius=9)
    pygame.draw.rect(screen, BLACK, rect, 2, border_radius=9)

    # Avoid rendering text while the card is nearly edge-on.
    if rect.width < 28:
        return

    label, is_red = card_display(card)
    color = RED if is_red else BLACK
    text = font.render(label, True, color)
    screen.blit(text, text.get_rect(center=rect.center))


def betting_amounts(
    state,
    player: int,
    first_bet: int,
    second_bet: int,
) -> dict:
    """Return exact chips paid now for Call and Raise.

    In this Five-Card Stud implementation:
    current_bet == max(round_contribution),
    and Raise pays `to_call + fixed_bet_size`.
    """
    obs = parse_observation(state, player)
    round_contrib = obs["round_contrib"]
    current_bet = max(round_contrib)
    to_call = max(0, current_bet - round_contrib[player])
    bet_size = first_bet if obs["round"] < 2 else second_bet

    return {
        "to_call": to_call,
        "raise_increment": bet_size,
        "raise_cost": to_call + bet_size,
        "raise_to": round_contrib[player] + to_call + bet_size,
    }


def action_label(
    state,
    player: int,
    action: int,
    first_bet: int = 2,
    second_bet: int = 4,
    include_amount: bool = True,
) -> str:
    amounts = betting_amounts(
        state, player, first_bet=first_bet, second_bet=second_bet
    )

    if action == 0:
        return "FOLD"

    if action == 1:
        if amounts["to_call"] == 0:
            return "CHECK"
        if include_amount:
            return f"CALL +{amounts['to_call']}"
        return "CALL"

    if action == 2:
        if include_amount:
            return f"RAISE +{amounts['raise_cost']}"
        return "RAISE"

    return f"ACTION {action}"



class App:
    def __init__(self, args):
        pygame.init()
        pygame.display.set_caption("Piecu kāršu studs — DeepCFR")
        self.screen = pygame.display.set_mode(
            (BASE_WIDTH, BASE_HEIGHT),
            pygame.RESIZABLE | pygame.DOUBLEBUF,
        )
        self.clock = pygame.time.Clock()

        # Base font sizes correspond to the original 1260x860 layout.
        # Fonts are recreated only when the window scale changes, so text
        # stays sharp instead of being scaled as a bitmap.
        self._font_scale = None
        self._refresh_fonts(force=True)

        self.game = pyspiel.load_game(args.game)
        self.first_bet = parse_game_param(args.game, "first_bet", 2)
        self.second_bet = parse_game_param(args.game, "second_bet", 4)
        self.human_player = args.human_player
        self.ai_player = 1 - self.human_player

        # By default every GUI launch gets a fresh seed from the OS.
        # If --seed is supplied, the whole session becomes reproducible.
        self.session_seed = (
            args.seed if args.seed is not None else secrets.randbits(64)
        )
        self.rng = random.Random(self.session_seed)

        # Keep card dealing and AI sampling on separate random streams.
        agent_seed = self.session_seed ^ 0x9E3779B97F4A7C15

        print(f"GUI session seed: {self.session_seed}")

        self.agent_rng = np.random.default_rng(agent_seed)

        agent_key = "random" if args.random_ai else args.agent
        if agent_key == "random":
            self.agent = RandomAgent()
            self.agent_name = "Nejaušais aģents"
        else:
            if not args.model or not args.model.exists():
                raise SystemExit(
                    "Gala DeepCFR modelis nav atrasts:\n"
                    f"{args.model}\n"
                    "Pārbaudi models/deepcfr_final/final_policy.pt."
                )
            if agent_key == "deepcfr":
                self.agent = DeepCFRAgent(
                    model_path=args.model,
                    device=args.device,
                )
                self.agent_name = "DeepCFR"
            elif agent_key == "hybrid":
                raw = json.loads(args.hybrid_config.read_text(encoding="utf-8"))
                cfg = OnlineRefinementConfig(
                    range_strength=float(raw["range_strength"]),
                    range_temperature=float(raw["range_temperature"]),
                    action_floor=float(raw["action_floor"]),
                    online_temperature=float(raw["online_temperature"]),
                    lambda3=float(raw["lambda3"]),
                    lambda4=float(raw["lambda4"]),
                    mc_budget=int(raw["mc_budget"]),
                )
                self.agent = HybridDeepCFRAgent(
                    game_spec=args.game,
                    model_path=args.model,
                    device=args.device,
                    workers=int(raw["workers"]),
                    seed=agent_seed,
                    config=cfg,
                )
                self.agent_name = "Hybrid DeepCFR"
            else:
                raise SystemExit(f"Nezināms aģents: {agent_key}")

        self.ai_delay_ms = args.ai_delay_ms
        self.ai_due_at = None
        self.last_ai_action = "-"
        self.last_ai_probs = None
        self.last_ai_prob_labels = None
        self.last_ai_ms = None
        self.ai_banner_until = 0
        self.message = ""
        self.total_score = [0.0, 0.0]
        self.hand_number = 0
        self.terminal_recorded = False

        # Optional, minimal human-versus-agent experiment. Normal GUI mode is
        # unchanged when --hands is omitted (0).
        if args.hands < 0:
            raise ValueError("--hands must be zero or a positive integer")
        self.target_hands = args.hands
        self.completed_human_returns: list[float] = []
        self.session_dir: Path | None = None
        if self.target_hands:
            session_id = (
                f"session_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
                f"_p{self.human_player}"
            )
            self.session_dir = args.results_dir / session_id
            self.session_dir.mkdir(parents=True, exist_ok=False)
            metadata = {
                "agent": agent_key,
                "model_path": str(args.model.resolve()) if agent_key != "random" else None,
                "game": args.game,
                "human_player": self.human_player,
                "ai_player": self.ai_player,
                "seed": self.session_seed,
                "target_hands": self.target_hands,
                "note": "Only completed hands are logged; AI probabilities are hidden during play.",
            }
            (self.session_dir / "config.json").write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"Eksperimenta rezultati: {self.session_dir}")

        # Card flip animation state.
        # Keys: ("human"|"opp", card_index), values: animation start time in ms.
        self.card_flip_started = {}
        self.card_flip_duration_ms = 360
        self.card_flip_stagger_ms = 90
        self._last_visible_cards = None

        self.buttons = {
            0: Button((220, 790, 205, 58), "FOLD"),
            1: Button((455, 790, 205, 58), "CHECK / CALL"),
            2: Button((690, 790, 205, 58), "RAISE"),
        }
        self.new_hand_button = Button((455, 790, 230, 58), "JAUNA IZSPĒLE")

        self.new_hand()

    # ------------------------------------------------------------------
    # Human experiment: persist each completed hand, plus running summary.
    # ------------------------------------------------------------------
    def _experiment_summary(self):
        returns = self.completed_human_returns
        n = len(returns)
        wins = [r for r in returns if r > 0]
        losses = [r for r in returns if r < 0]
        draws = n - len(wins) - len(losses)
        human_cph = sum(returns) / n if n else 0.0
        avg_win = sum(wins) / len(wins) if wins else None
        avg_loss = sum(losses) / len(losses) if losses else None
        return {
            "agent": self.agent_name,
            "hands_completed": n,
            "hands_target": self.target_hands,
            "human_player": self.human_player,
            "human_cph": round(human_cph, 6),
            "ai_cph": round(-human_cph, 6),
            "human_wins": len(wins),
            "human_losses": len(losses),
            "draws": draws,
            "human_win_pct": round(100.0 * len(wins) / n, 4) if n else 0.0,
            "ai_win_pct": round(100.0 * len(losses) / n, 4) if n else 0.0,
            "human_avg_win_chips": round(avg_win, 4) if avg_win is not None else None,
            "human_avg_loss_chips": round(avg_loss, 4) if avg_loss is not None else None,
            "ai_avg_win_chips": round(-avg_loss, 4) if avg_loss is not None else None,
            "ai_avg_loss_chips": round(-avg_win, 4) if avg_win is not None else None,
        }

    def _record_experiment_hand(self, returns):
        if self.session_dir is None:
            return
        human_net = float(returns[self.human_player])
        ai_net = float(returns[self.ai_player])
        if abs(human_net + ai_net) > 1e-8:
            raise RuntimeError("Expected zero-sum returns for this game")

        row = {
            "hand": len(self.completed_human_returns) + 1,
            "human_player": self.human_player,
            "human_net": human_net,
            "ai_net": ai_net,
            "outcome": "win" if human_net > 0 else "loss" if human_net < 0 else "draw",
        }
        csv_path = self.session_dir / "hands.csv"
        with csv_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        self.completed_human_returns.append(human_net)
        summary = self._experiment_summary()

        summary_json = self.session_dir / "summary.json"
        temp_json = summary_json.with_suffix(".json.tmp")
        temp_json.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temp_json.replace(summary_json)
        summary_csv = self.session_dir / "summary.csv"
        temp_csv = summary_csv.with_suffix(".csv.tmp")
        with temp_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary))
            writer.writeheader()
            writer.writerow(summary)
        temp_csv.replace(summary_csv)

        print(
            f"Pabeigtas {summary['hands_completed']}/{self.target_hands}; "
            f"cilveka CPH={summary['human_cph']:+.3f}, "
            f"uzvaras={summary['human_win_pct']:.1f}%"
        )
        if len(self.completed_human_returns) >= self.target_hands:
            print(f"Eksperiments pabeigts. Rezultati: {self.session_dir}")

    # ------------------------------------------------------------------
    # Responsive layout helpers
    # ------------------------------------------------------------------
    def _transform(self):
        width, height = self.screen.get_size()
        scale = min(width / BASE_WIDTH, height / BASE_HEIGHT)
        offset_x = (width - BASE_WIDTH * scale) / 2.0
        offset_y = (height - BASE_HEIGHT * scale) / 2.0
        return scale, offset_x, offset_y

    def _s(self, value):
        scale, _, _ = self._transform()
        return max(1, int(round(value * scale)))

    def _p(self, x, y):
        scale, ox, oy = self._transform()
        return (
            int(round(ox + x * scale)),
            int(round(oy + y * scale)),
        )

    def _r(self, rect):
        x, y, w, h = rect
        scale, ox, oy = self._transform()
        return pygame.Rect(
            int(round(ox + x * scale)),
            int(round(oy + y * scale)),
            max(1, int(round(w * scale))),
            max(1, int(round(h * scale))),
        )

    def _refresh_fonts(self, force=False):
        scale, _, _ = self._transform() if hasattr(self, "screen") else (1.0, 0, 0)
        # Avoid rebuilding fonts on every frame for tiny resize changes.
        rounded = round(scale, 3)
        if not force and rounded == self._font_scale:
            return
        self._font_scale = rounded

        def font(size, bold=False, family="arial"):
            px = max(11, int(round(size * scale)))
            return pygame.font.SysFont(family, px, bold=bold)

        self.font_small = font(20)
        self.font = font(24)
        self.font_big = font(34, bold=True)
        self.font_title = font(31, bold=True)
        self.font_card = font(33, bold=True, family="dejavusans")

    def _sync_button_rects(self):
        for button in self.buttons.values():
            button.update_rect(self._r(button.base_rect))
        self.new_hand_button.update_rect(self._r(self.new_hand_button.base_rect))

    def _visible_cards_snapshot(self):
        obs = parse_observation(self.state, self.human_player)
        terminal_cards = parse_terminal_cards(self.state)

        opp_cards = ["??"] + obs["opp_up"]
        if self.state.is_terminal() and self.ai_player in terminal_cards:
            opp_cards = terminal_cards[self.ai_player]

        own_cards = [obs["hidden"]] + obs["own_up"]
        if self.state.is_terminal() and self.human_player in terminal_cards:
            own_cards = terminal_cards[self.human_player]

        return {
            "opp": list(opp_cards),
            "human": list(own_cards),
        }

    def _mark_newly_visible_cards(self, force_all=False):
        current = self._visible_cards_snapshot()
        now = pygame.time.get_ticks()

        if self._last_visible_cards is None or force_all:
            delay_index = 0
            for side in ("opp", "human"):
                for i, card in enumerate(current[side]):
                    # Do not animate placeholders or the hidden opponent hole card.
                    if card not in ("--", "??", ""):
                        self.card_flip_started[(side, i)] = (
                            now + delay_index * self.card_flip_stagger_ms
                        )
                        delay_index += 1
        else:
            delay_index = 0
            for side in ("opp", "human"):
                previous = self._last_visible_cards[side]
                for i, card in enumerate(current[side]):
                    old = previous[i] if i < len(previous) else "--"
                    if card not in ("--", "??", "") and card != old:
                        self.card_flip_started[(side, i)] = (
                            now + delay_index * self.card_flip_stagger_ms
                        )
                        delay_index += 1

        self._last_visible_cards = current

    def _flip_progress(self, side, index):
        started = self.card_flip_started.get((side, index))
        if started is None:
            return None

        now = pygame.time.get_ticks()
        if now < started:
            return 0.0

        progress = (now - started) / self.card_flip_duration_ms
        if progress >= 1.0:
            self.card_flip_started.pop((side, index), None)
            return None

        return progress

    def new_hand(self):
        if self.target_hands and len(self.completed_human_returns) >= self.target_hands:
            return
        self.agent.reset_hand()
        self.state = self.game.new_initial_state()
        auto_resolve_chance(self.state, self.rng)

        self.hand_number += 1
        self.terminal_recorded = False
        self.last_ai_action = "-"
        self.last_ai_probs = None
        self.last_ai_prob_labels = None
        self.last_ai_ms = None
        self.ai_banner_until = 0
        self.message = ""
        self.card_flip_started.clear()
        self._last_visible_cards = None
        self._mark_newly_visible_cards(force_all=True)

        self._schedule_ai_if_needed()

    def _schedule_ai_if_needed(self):
        if (
            not self.state.is_terminal()
            and not self.state.is_chance_node()
            and self.state.current_player() == self.ai_player
        ):
            self.ai_due_at = pygame.time.get_ticks() + self.ai_delay_ms
        else:
            self.ai_due_at = None

    def _post_action(self):
        auto_resolve_chance(self.state, self.rng)
        self._mark_newly_visible_cards()

        if self.state.is_terminal():
            if not self.terminal_recorded:
                returns = self.state.returns()
                self.total_score[0] += returns[0]
                self.total_score[1] += returns[1]
                self.terminal_recorded = True
                self._record_experiment_hand(returns)

                human_return = returns[self.human_player]
                if human_return > 0:
                    self.message = f"Tu uzvari {human_return:+.0f}"
                elif human_return < 0:
                    self.message = f"{self.agent_name} uzvar {-human_return:+.0f}"
                else:
                    self.message = "Neizšķirts"
            self.ai_due_at = None
        else:
            self._schedule_ai_if_needed()

    def human_action(self, action: int):
        if self.state.is_terminal():
            return
        if self.state.current_player() != self.human_player:
            return
        if action not in self.state.legal_actions():
            return

        self.state.apply_action(action)
        self._post_action()

    def maybe_ai_action(self):
        if self.ai_due_at is None:
            return
        if pygame.time.get_ticks() < self.ai_due_at:
            return
        if self.state.is_terminal():
            self.ai_due_at = None
            return
        if self.state.current_player() != self.ai_player:
            self.ai_due_at = None
            return

        # Capture the betting situation BEFORE the action changes the state.
        labels_before_action = {
            a: action_label(
                self.state,
                self.ai_player,
                a,
                self.first_bet,
                self.second_bet,
                include_amount=True,
            )
            for a in (0, 1, 2)
        }

        start = time.perf_counter()
        decision_seed = int(self.agent_rng.integers(1, np.iinfo(np.int64).max))
        output = self.agent.action_probabilities(
            self.state,
            self.ai_player,
            decision_seed=decision_seed,
        )
        legal = [int(a) for a in self.state.legal_actions()]
        action = choose_with_rng(output.probs, legal, self.agent_rng)
        probs = output.probs
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        self.last_ai_action = labels_before_action.get(
            action, f"ACTION {action}"
        )
        self.last_ai_probs = probs
        self.last_ai_prob_labels = labels_before_action
        self.last_ai_ms = elapsed_ms
        self.ai_banner_until = pygame.time.get_ticks() + 1300

        self.state.apply_action(action)
        self.ai_due_at = None
        self._post_action()

    def draw_cards(self, obs):
        card_w, card_h, gap = 88, 124, 14
        start_x = 155

        terminal_cards = parse_terminal_cards(self.state)

        # Opponent row
        opp_cards = ["??"] + obs["opp_up"]
        if self.state.is_terminal() and self.ai_player in terminal_cards:
            opp_cards = terminal_cards[self.ai_player]

        for i, card in enumerate(opp_cards):
            x = start_x + i * (card_w + gap)
            draw_card(
                self.screen,
                self._r((x, 205, card_w, card_h)),
                card,
                hidden=(card in ("??", "--") and i == 0),
                font=self.font_card,
                flip_progress=self._flip_progress("opp", i),
            )

        # Human row
        own_cards = [obs["hidden"]] + obs["own_up"]
        if self.state.is_terminal() and self.human_player in terminal_cards:
            own_cards = terminal_cards[self.human_player]

        for i, card in enumerate(own_cards):
            x = start_x + i * (card_w + gap)
            draw_card(
                self.screen,
                self._r((x, 540, card_w, card_h)),
                card,
                hidden=False,
                font=self.font_card,
                flip_progress=self._flip_progress("human", i),
            )

    def draw_right_panel(self, obs):
        panel = self._r((760, 82, 430, 655))
        pygame.draw.rect(
            self.screen,
            PANEL,
            panel,
            border_radius=self._s(14),
        )

        x = panel.left + self._s(24)
        y = panel.top + self._s(18)
        content_width = panel.width - self._s(48)

        # Reserve a fixed lower section for all three policy probabilities.
        policy_top = panel.bottom - self._s(132)
        top_content_bottom = policy_top - self._s(12)

        def label_value(
            label,
            value,
            value_color=WHITE,
            base_step=48,
            value_font=None,
        ):
            nonlocal y
            value_font = value_font or self.font

            label_img = self.font_small.render(label, True, MUTED)
            self.screen.blit(label_img, (x, y))
            y += label_img.get_height() + self._s(2)

            available_h = max(self._s(34), top_content_bottom - y)
            used = blit_wrapped_text(
                self.screen,
                str(value),
                value_font,
                value_color,
                pygame.Rect(x, y, content_width, available_h),
                line_gap=self._s(1),
            )
            used = max(used, value_font.get_linesize())
            y += max(used + self._s(6), self._s(base_step))

        hand_label = (
            f"{self.hand_number}/{self.target_hands}"
            if self.target_hands else self.hand_number
        )
        label_value("Izspēle", hand_label)
        label_value("Likmju kārta", obs["round"] + 1)
        label_value("Banka", obs["pot"], GOLD)

        if self.state.is_terminal():
            status = "Izspēle pabeigta"
        elif self.state.is_chance_node():
            status = "Kāršu izdale"
        elif self.state.current_player() == self.human_player:
            status = "Tavs gājiens"
        else:
            status = f"{self.agent_name} domā"
        label_value("Statuss", status)

        if (
            not self.state.is_terminal()
            and not self.state.is_chance_node()
            and self.state.current_player() == self.human_player
        ):
            amounts = betting_amounts(
                self.state,
                self.human_player,
                self.first_bet,
                self.second_bet,
            )
            if amounts["to_call"] == 0:
                current_cost = (
                    f"CHECK = +0  |  RAISE = +{amounts['raise_cost']}"
                )
            else:
                current_cost = (
                    f"CALL = +{amounts['to_call']}  |  "
                    f"RAISE = +{amounts['raise_cost']}"
                )
        else:
            current_cost = "-"

        label_value(
            "Tava iespējamā likme",
            current_cost,
            base_step=58,
            value_font=self.font,
        )

        if y < top_content_bottom:
            label_img = self.font_small.render(
                "Pēdējais AI lēmums",
                True,
                MUTED,
            )
            self.screen.blit(label_img, (x, y))
            y += label_img.get_height() + self._s(2)

            decision_color = GOLD if self.last_ai_action != "-" else WHITE
            decision_font = (
                self.font
                if len(self.last_ai_action) > 18
                else self.font_big
            )

            remaining = max(self._s(34), top_content_bottom - y)
            used = blit_wrapped_text(
                self.screen,
                self.last_ai_action,
                decision_font,
                decision_color,
                pygame.Rect(x, y, content_width, remaining),
                line_gap=self._s(1),
            )
            y += max(used, decision_font.get_linesize()) + self._s(5)

        if y < top_content_bottom:
            latency = (
                "-"
                if self.last_ai_ms is None
                else f"{self.last_ai_ms:.2f} ms"
            )
            latency_img = self.font_small.render(
                f"AI lēmuma laiks: {latency}",
                True,
                MUTED,
            )
            self.screen.blit(latency_img, (x, y))

        # Policy section is anchored to the panel bottom.
        pygame.draw.line(
            self.screen,
            (55, 63, 70),
            (x, policy_top - self._s(8)),
            (panel.right - self._s(24), policy_top - self._s(8)),
            max(1, self._s(1)),
        )

        py = policy_top
        if self.target_hands:
            title_img = self.font_small.render(
                "Eksperimenta statistika",
                True,
                MUTED,
            )
            self.screen.blit(title_img, (x, py))
            py += title_img.get_height() + self._s(6)
            info = self._experiment_summary()
            win_txt = ("-" if info["human_avg_win_chips"] is None
                       else f"{info['human_avg_win_chips']:+.2f}")
            loss_txt = ("-" if info["human_avg_loss_chips"] is None
                        else f"{info['human_avg_loss_chips']:.2f}")
            rows = (
                f"Pabeigtas: {info['hands_completed']}/{self.target_hands}",
                f"CPH: {info['human_cph']:+.3f} | Uzvaras: {info['human_win_pct']:.1f}%",
                f"Vid. + / -: {win_txt} / {loss_txt}",
            )
            for line in rows:
                txt = self.font_small.render(line, True, WHITE)
                self.screen.blit(txt, (x, py))
                py += txt.get_height() + self._s(4)
            return

        title_img = self.font_small.render(
            "Politikas varbūtības pirms šī lēmuma",
            True,
            MUTED,
        )
        self.screen.blit(title_img, (x, py))
        py += title_img.get_height() + self._s(7)

        fallback = {0: "FOLD", 1: "CHECK/CALL", 2: "RAISE"}

        if self.last_ai_probs is None:
            for action in range(3):
                row = f"{fallback[action]}: -"
                txt = self.font_small.render(row, True, WHITE)
                self.screen.blit(txt, (x, py))
                py += txt.get_height() + self._s(4)
        else:
            for action in range(3):
                p = float(self.last_ai_probs.get(action, 0.0))
                label = (
                    self.last_ai_prob_labels.get(action, fallback[action])
                    if self.last_ai_prob_labels
                    else fallback[action]
                )
                row = f"{label}: {p * 100:5.2f}%"
                txt = self.font_small.render(row, True, WHITE)
                self.screen.blit(txt, (x, py))
                py += txt.get_height() + self._s(4)

    def draw(self):
        self._refresh_fonts()
        self._sync_button_rects()

        self.screen.fill(TABLE_DARK)

        table_rect = self._r((45, 50, 700, 645))
        pygame.draw.rect(
            self.screen,
            TABLE,
            table_rect,
            border_radius=self._s(110),
        )
        pygame.draw.rect(
            self.screen,
            (159, 130, 76),
            table_rect,
            self._s(5),
            border_radius=self._s(110),
        )

        obs = parse_observation(self.state, self.human_player)

        title = self.font_title.render("PIECU KĀRŠU STUDS", True, WHITE)
        title_rect = title.get_rect(
            centerx=table_rect.centerx,
            top=self._p(0, 88)[1],
        )
        self.screen.blit(title, title_rect)

        opp = self.font.render(self.agent_name, True, WHITE)
        self.screen.blit(opp, self._p(155, 158))

        human = self.font.render("TU", True, WHITE)
        self.screen.blit(human, self._p(155, 492))

        self.draw_cards(obs)
        self.draw_right_panel(obs)

        score = self.font_small.render(
            f"Sesijas rezultāts — Tu: {self.total_score[self.human_player]:+.0f}   "
            f"AI: {self.total_score[self.ai_player]:+.0f}",
            True,
            WHITE,
        )
        self.screen.blit(score, self._p(78, 712))

        # Short AI-action notification, kept inside the table and scaled.
        if (
            self.last_ai_action != "-"
            and pygame.time.get_ticks() < self.ai_banner_until
        ):
            banner = self._r((205, 358, 390, 62))
            pygame.draw.rect(
                self.screen,
                PANEL,
                banner,
                border_radius=self._s(12),
            )
            pygame.draw.rect(
                self.screen,
                GOLD,
                banner,
                self._s(2),
                border_radius=self._s(12),
            )
            banner_font = (
                self.font
                if len(self.last_ai_action) > 18
                else self.font_big
            )
            banner_text = banner_font.render(
                f"AI: {self.last_ai_action}",
                True,
                GOLD,
            )
            self.screen.blit(
                banner_text,
                banner_text.get_rect(center=banner.center),
            )

        mouse = pygame.mouse.get_pos()

        if self.state.is_terminal():
            # Result has its own row below the right panel, never sharing
            # coordinates with the policy rows.
            result_rect = self._r((760, 742, 430, 40))
            msg = self.font.render(self.message, True, GOLD)
            self.screen.blit(msg, msg.get_rect(center=result_rect.center))

            experiment_finished = (
                self.target_hands > 0
                and len(self.completed_human_returns) >= self.target_hands
            )
            self.new_hand_button.enabled = not experiment_finished
            self.new_hand_button.label = (
                "PABEIGTS" if experiment_finished else "JAUNA IZSPĒLE"
            )
            self.new_hand_button.draw(
                self.screen,
                self.font,
                mouse,
                border_radius=self._s(10),
                border_width=self._s(2),
            )
        else:
            legal = (
                set(self.state.legal_actions())
                if self.state.current_player() == self.human_player
                else set()
            )
            for action, button in self.buttons.items():
                button.enabled = action in legal
                button.label = action_label(
                    self.state,
                    self.human_player,
                    action,
                    self.first_bet,
                    self.second_bet,
                    include_amount=True,
                )
                button.draw(
                    self.screen,
                    self.font_small,
                    mouse,
                    border_radius=self._s(10),
                    border_width=self._s(2),
                )

        pygame.display.flip()

    def run(self):
        running = True
        while running:
            self.clock.tick(FPS)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.VIDEORESIZE:
                    width = max(MIN_WIDTH, event.w)
                    height = max(MIN_HEIGHT, event.h)
                    self.screen = pygame.display.set_mode(
                        (width, height),
                        pygame.RESIZABLE | pygame.DOUBLEBUF,
                    )
                    self._refresh_fonts(force=True)

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False

                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if self.state.is_terminal():
                        if self.new_hand_button.clicked(event.pos):
                            self.new_hand()
                    else:
                        for action, button in self.buttons.items():
                            if button.clicked(event.pos):
                                self.human_action(action)
                                break

            self.maybe_ai_action()
            self.draw()

        try:
            self.agent.close()
        finally:
            pygame.quit()


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--agent", default="deepcfr", choices=["deepcfr", "hybrid", "random"])
    p.add_argument("--hybrid-config", type=Path, default=DEFAULT_HYBRID_CONFIG)
    p.add_argument("--random-ai", action="store_true", help="Legacy alias for --agent random")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--human-player", type=int, default=0, choices=[0, 1])
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--ai-delay-ms", type=int, default=450)
    p.add_argument("--game", default=DEFAULT_GAME)
    p.add_argument("--hands", type=int, default=0,
                   help="Number of completed hands in a human experiment; 0 = normal GUI")
    p.add_argument("--results-dir", type=Path,
                   default=REPO_ROOT / "results" / "human_vs_deepcfr",
                   help="Base directory for uniquely named session folders")
    return p


if __name__ == "__main__":
    App(build_parser().parse_args()).run()
