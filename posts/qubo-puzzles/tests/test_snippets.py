"""The post's three scripts end to end, on fixed, hand-written answers (the `canned` fixture; nothing is solved).

Each test runs a script as a reader would (runpy, run as __main__), with fourcolors.qubo.solve patched to return
an answer written by hand in this file, and checks what the script printed and the model it sent."""
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def run(name, capsys):
    g = runpy.run_path(str(HERE / name), run_name="__main__")
    return g, capsys.readouterr().out.splitlines()


# ---- n_queens.py ----------------------------------------------------------------------------------

EIGHT_QUEENS = [(0, 0), (1, 4), (2, 7), (3, 5), (4, 2), (5, 6), (6, 1), (7, 3)]   # a known 8-queens board


def board(queens, size=8):
    x = [0] * (size * size)
    for r, c in queens:
        x[r * size + c] = 1
    return x


def test_n_queens_accepts_a_valid_board(canned, capsys):
    canned.solution = board(EIGHT_QUEENS)
    g, out = run("n_queens.py", capsys)
    call = canned.calls[0]
    assert call["n"] == 64 and call["m"] == 8 + 8 + 15 + 15 and call["time_limit_s"] == 1
    assert out[0] == "finished"
    assert "'feasible': True" in out[1]
    assert out[2] == str(EIGHT_QUEENS)
    assert out[3] == "True"
    assert g["model"].feasible(board(EIGHT_QUEENS))


def test_n_queens_rejects_queens_on_one_diagonal(canned, capsys):
    rooks = [(i, i) for i in range(8)]              # one per row and column, all on one diagonal
    canned.solution = board(rooks)
    g, out = run("n_queens.py", capsys)
    assert "'feasible': False" in out[1]            # the model's rows reject it
    assert out[3] == "False"                        # and so does the independent board check
    assert not g["model"].feasible(board(rooks))


def test_n_queens_no_answer(canned, capsys):
    canned.solution = lambda call: None
    _, out = run("n_queens.py", capsys)
    assert out[-1] == "no_feasible_found"


# ---- sudoku.py ------------------------------------------------------------------------------------

SOLVED = ["534678912", "672195348", "198342567", "859761423", "426853791",   # the puzzle's published solution
          "713924856", "961537284", "287419635", "345286179"]


def sudoku_answer(choices, rows):
    return [int(int(rows[r][c]) == d) for r, c, d in choices]


def test_sudoku_model_size_and_valid_grid(canned, capsys):

    # the answer needs the script's own variable order, so read it from a first run, then feed the grid
    canned.solution = lambda call: None
    g, _ = run("sudoku.py", capsys)
    choices = g["choices"]
    canned.calls.clear()
    canned.solution = sudoku_answer(choices, SOLVED)
    g, out = run("sudoku.py", capsys)
    assert out[0] == "153 204"
    assert canned.calls[0]["n"] == 153 and canned.calls[0]["m"] == 204 and canned.calls[0]["time_limit_s"] == 5
    assert out[1] == "finished"
    assert out[2:11] == SOLVED
    assert out[11] == "True"


def test_sudoku_rejects_a_broken_grid(canned, capsys):
    canned.solution = lambda call: None
    g, _ = run("sudoku.py", capsys)
    rows = list(SOLVED)
    rows[0] = "534678921"                           # swap the last two digits of row 1: columns 8 and 9 break
    canned.solution = sudoku_answer(g["choices"], rows)
    g, out = run("sudoku.py", capsys)
    assert out[-1] == "False"
    assert not g["model"].feasible(sudoku_answer(g["choices"], rows))


def test_sudoku_no_answer(canned, capsys):
    canned.solution = lambda call: None
    _, out = run("sudoku.py", capsys)
    assert out[-1] == "no_feasible_found"


# ---- map_coloring.py ------------------------------------------------------------------------------

def test_map_coloring_models_and_clash_count(canned, capsys):
    # every call: each state gets color 0, except Nevada (color 1); hand-written, not searched
    def answer(call):
        k = 4 if call["n"] == 196 else 3
        states = sorted({s for b in BORDERS for s in b.split("-")})
        x = [0] * call["n"]
        for i, s in enumerate(states):
            x[i * k + (1 if s == "NV" else 0)] = 1
        return x

    canned.solution = answer
    g, out = run("map_coloring.py", capsys)
    assert len(g["edges"]) == 107 and len(g["states"]) == 49
    sizes = [(c["n"], c["m"], c["time_limit_s"]) for c in canned.calls]
    assert sizes == [(196, 49 + 4 * 107, 5), (147, 49, 5), (147, 49 + 3 * 107, 5)]
    # 107 borders, minus Nevada's 5, share color 0: the clashes are counted on the border list
    assert out == ["('finished', 102)"] * 3


def test_map_coloring_rejects_a_state_without_one_color(canned, capsys):
    canned.solution = lambda call: [0] * call["n"]  # no state colored
    _, out = run("map_coloring.py", capsys)
    assert out == ["('finished', 'invalid: a state without exactly one color')"] * 3


def test_map_coloring_no_answer(canned, capsys):
    canned.solution = lambda call: None
    _, out = run("map_coloring.py", capsys)
    assert out == ["('finished', 'no_feasible_found')"] * 3


BORDERS = """
    AL-FL AL-GA AL-MS AL-TN AR-LA AR-MO AR-MS AR-OK AR-TN AR-TX AZ-CA AZ-NM
    AZ-NV AZ-UT CA-NV CA-OR CO-KS CO-NE CO-NM CO-OK CO-UT CO-WY CT-MA CT-NY
    CT-RI DC-MD DC-VA DE-MD DE-NJ DE-PA FL-GA GA-NC GA-SC GA-TN IA-IL IA-MN
    IA-MO IA-NE IA-SD IA-WI ID-MT ID-NV ID-OR ID-UT ID-WA ID-WY IL-IN IL-KY
    IL-MO IL-WI IN-KY IN-MI IN-OH KS-MO KS-NE KS-OK KY-MO KY-OH KY-TN KY-VA
    KY-WV LA-MS LA-TX MA-NH MA-NY MA-RI MA-VT MD-PA MD-VA MD-WV ME-NH MI-OH
    MI-WI MN-ND MN-SD MN-WI MO-NE MO-OK MO-TN MS-TN MT-ND MT-SD MT-WY NC-SC
    NC-TN NC-VA ND-SD NE-SD NE-WY NH-VT NJ-NY NJ-PA NM-OK NM-TX NV-OR NV-UT
    NY-PA NY-VT OH-PA OH-WV OK-TX OR-WA PA-WV SD-WY TN-VA UT-WY VA-WV
""".split()
