"""Every exclusion rule of the frozen protocol, defined once.

No other module reimplements these rules. If a rule changes, it changes here, and the
change is an amendment to docs/decisions.md.
"""
import numpy as np
import pandas as pd

from config.config import (EXCLUDED_GAME_IDS, MAX_COMBINE_GAP_S, MAX_PLAUSIBLE_SPEED,
                           MIN_COMBINE_FRAMES, MIN_ROUTE_FRAMES, POSITIONS, ROOKIE_SEASON)

PLAY_KEYS: list[str] = ["game_id", "play_id", "nfl_id"]


def regular_season_games(games: pd.DataFrame) -> pd.DataFrame:
    """Regular-season games, minus the game absent from both sources.

    Args:
        games: The games table.

    Returns:
        game_id and season for the retained games.
    """
    out = games.loc[games.season_type == "REG", ["game_id", "season"]]
    return out[~out.game_id.isin(EXCLUDED_GAME_IDS)]


def cohort_players(combine_results: pd.DataFrame) -> pd.DataFrame:
    """Players of the studied position group, by their Combine position.

    `combine_position` is used rather than `players.nfl_position` because the two
    disagree for 36 of 510 players, mostly DL at the Combine and OLB in the NFL.

    Args:
        combine_results: The combine_results table.

    Returns:
        nfl_id and combine_position for the retained players.
    """
    mask = combine_results.combine_position.isin(POSITIONS)
    return combine_results.loc[mask, ["nfl_id", "combine_position"]]


def eligible_plays(player_play: pd.DataFrame, games: pd.DataFrame,
                   players: pd.DataFrame, combine_results: pd.DataFrame) -> pd.DataFrame:
    """Plays that pass every eligibility rule, with the season in the league added.

    Args:
        player_play: The player_play table.
        games: The games table.
        players: The players table.
        combine_results: The combine_results table.

    Returns:
        The retained plays, with season and season_in_league.
    """
    cohort = cohort_players(combine_results)
    reg = regular_season_games(games)
    out = (player_play[player_play.nfl_id.isin(set(cohort.nfl_id))
                       & (player_play.play_nullified_by_penalty != "Y")]
           .merge(reg, on="game_id")
           .merge(players[["nfl_id", "draft_year"]], on="nfl_id"))
    out["season_in_league"] = out.season - out.draft_year + 1
    return out


def rookie_window(plays: pd.DataFrame) -> pd.DataFrame:
    """Plays from a player's rookie season only.

    This is the only window in which a defence has no NFL tape on the player, so it is
    the only window in which pre-snap behaviour can be attributed to pre-draft
    information.

    Args:
        plays: Output of eligible_plays.

    Returns:
        The rookie-season rows.
    """
    return plays[plays.season_in_league == ROOKIE_SEASON]


def clean_routes(track: pd.DataFrame) -> pd.DataFrame:
    """Tracking rows for routes that can be measured.

    Drops plays with more or less than one ball_snap timestamp, routes shorter than
    MIN_ROUTE_FRAMES frames in the window, and routes containing a frame above
    MAX_PLAUSIBLE_SPEED, which is a sensor error rather than a sprint.

    Args:
        track: Tracking rows with a parsed time column.

    Returns:
        The retained rows.
    """
    snaps = track[track.event == "ball_snap"].groupby(PLAY_KEYS).time.nunique()
    single = snaps[snaps == 1].index
    track = track.set_index(PLAY_KEYS)
    track = track.loc[track.index.intersection(single)].reset_index()
    frames = track.groupby(PLAY_KEYS).size()
    fast = track.groupby(PLAY_KEYS).s.max()
    keep = frames[(frames >= MIN_ROUTE_FRAMES)].index.intersection(fast[fast <= MAX_PLAUSIBLE_SPEED].index)
    track = track.set_index(PLAY_KEYS)
    return track.loc[track.index.intersection(keep)].reset_index()


def clean_combine_attempts(ct: pd.DataFrame) -> pd.DataFrame:
    """Combine tracking rows for attempts that can be measured.

    Drops attempts shorter than MIN_COMBINE_FRAMES frames and attempts containing a
    frame gap longer than MAX_COMBINE_GAP_S, which marks a broken recording.

    Args:
        ct: combine_tracking rows for PLAYER entities, with a parsed time column.

    Returns:
        The retained rows.
    """
    keys = ["nfl_id", "drill_name", "attempt"]
    ct = ct.sort_values("time")
    gaps = ct.groupby(keys, sort=False).time.diff().dt.total_seconds()
    broken = ct.loc[gaps > MAX_COMBINE_GAP_S, keys].drop_duplicates()
    sizes = ct.groupby(keys).size()
    short = sizes[sizes < MIN_COMBINE_FRAMES].index
    ct = ct.set_index(keys)
    drop = pd.MultiIndex.from_frame(broken).union(short)
    return ct.loc[ct.index.difference(drop)].reset_index()


def defensive_team(plays: pd.DataFrame, games: pd.DataFrame) -> pd.Series:
    """The team on defence for each play.

    The column does not exist in the data and is derived from the team in possession
    and the two teams of the game.

    Args:
        plays: Plays with possession_team and game_id.
        games: The games table.

    Returns:
        The defensive team abbreviation, aligned with plays.
    """
    merged = plays.merge(games[["game_id", "home_team_abbr", "visitor_team_abbr"]], on="game_id", how="left")
    return pd.Series(np.where(merged.possession_team == merged.home_team_abbr,
                              merged.visitor_team_abbr, merged.home_team_abbr), index=plays.index)
