from pathlib import Path

START_STATES = Path(__file__).resolve().parent.parent / "start_states"


def test_all_start_states_share_one_save_format():
    """Every episode reset reloads the start state into a running emulator.
    A state saved in an older PyBoy format leaves the CPU cycle counter out
    of step with the timers when it is reloaded, and the compiled emulator
    then runs away and can hang mid-frame. The first byte of a PyBoy save
    state is its format version."""
    versions = {path.name: path.read_bytes()[0] for path in sorted(START_STATES.glob("*.state"))}

    assert versions, "no start states found"
    assert len(set(versions.values())) == 1, versions
