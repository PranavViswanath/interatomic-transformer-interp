"""Check the numbers in README.md and docs/index.html against results/."""
import html, json, os, re, sys
sys.stdout.reconfigure(encoding='utf-8')

os.chdir(os.path.dirname(os.path.abspath(__file__)))
find, motion, oxides, other, official = (json.load(open(f'results/{n}.json')) for n in ('01_find', '02_motion', '03_real_oxides', '04_everything_else', '05_official'))
readme = re.sub(r'\s+', ' ', open('README.md', encoding='utf-8').read().replace('**', '')); page = re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', '', open('docs/index.html', encoding='utf-8').read())))
a, b, w = oxides['as trained'], oxides['six off'], oxides['wider set off']; key = 'extra_eV_per_plus_u_atom'; bad = 0


def say(text, where, true=True):
    global bad; ok = text in where and true; bad += not ok; print('ok  ' if ok else 'BAD ', text)


say(f"{find['hidden']:,} hidden neurons", readme); say(f"{find['hidden']:,} neurons set to zero", page)
say(f"| {find['plus_u'][0]:.1f} eV | {find['plus_u'][6]:.1f} eV | 50 random sets of six leave {min(find['random_six']):.1f} to {max(find['random_six']):.1f} eV", readme)
say(f"| {find['held'][0]:.1f} eV | {find['held'][6]:.1f} eV |", readme); say(f"| {find['other'][0]:.2f} eV | {find['other'][6]:.2f} eV |", readme)
say(f"from {find['plus_u'][3]:.1f} to {find['plus_u'][4]:.1f} eV", readme)
say("all of the metal's attention, on all seven metals", readme, min(v[2] for v in find['attention_to_oxygen'].values()) > .99)
say('The six neurons stay near zero for molybdenum alone and for copper with oxygen', readme, max(find['fire']['Mo alone'] + find['fire']['Cu with O']) < 1 < min(find['fire']['Mo with O']))
say(f"{oxides['oxides']:,} real oxides and fluorides | {a[key]:.2f} eV | {b[key]:.2f} eV", readme); say(f"{oxides['oxides']:,} real oxides and fluorides, the extra energy per metal atom drops from {a[key]:.2f} to {b[key]:.2f} eV", page)
say(f"| {a['force_error_meV_A']['UO']:.0f} meV/Å | {b['force_error_meV_A']['UO']:.0f} meV/Å | better on {100 * oxides['forces_better_on']:.0f}%", readme)
say(f"{oxides['others']:,} more from MatPES", readme); say(f"{a['energy_error_meV_per_atom']['nO']:.1f} meV/atom | {b['energy_error_meV_per_atom']['nO']:.1f} meV/atom", readme); say(f"{a['force_error_meV_A']['nO']:.0f} meV/Å | {b['force_error_meV_A']['nO']:.0f} meV/Å", readme)
say('brings it to 0.14 eV', readme, abs(w[key] - .14) < .005); say('brings that 0.4 down to 0.14 eV', page, abs(w[key] - .14) < .005)
say(f"{other['all']['structures']:,} materials the rule doesn't apply to", readme); say(f"median {other['all']['median']:.2f} meV/atom, {100 * other['share_under_5_meV']:.0f}% under 5", readme)
say(f"by {other['wider set']['median']:.1f} meV per atom instead of {other['all']['median']:.2f}", readme)
say(f"{other['all']['structures']:,} materials the rule doesn’t apply to", page); say('About 0.4 eV per metal atom is still there', page, abs(b[key] - .4) < .05); top = max(other[k]['largest'] for k in ('crystals, surfaces and molecules', 'small clusters')); say(f'move by up to {top:.0f} meV per atom', page); say(f'up to {top:.0f} meV per atom', readme); say('Half of the top ten contain rhenium', readme, sum('Re' in m[0] for m in other['moved most']) == 5); say('On 1,700 more', page, oxides['others'] == 1700); say('Half of them move by less than 0.3 meV per atom', page, other['all']['median'] < .3); say(f"{100 * other['share_under_5_meV']:.0f}% by less than 5", page)
say(f"on {len(official['structures'])} structures, to 0.000002 eV per atom", readme, official['largest_difference_eV_per_atom'] < 2e-6)
say('it moves into the hollow between three atoms', readme, len(motion['six off'][0]['metals_within_2p4_A']) == 3); say('gets stuck on top of it', readme, len(motion['as trained'][0]['metals_within_2p4_A']) == 1)
T, S = motion['as trained'], motion['six off']; n = lambda R: [len(r['metals_within_2p4_A']) for r in R]; e = lambda R: sorted(r['energy_eV'] for r in R)
say(f"on one atom ({n(T).count(1)}) or forced between three ({n(T).count(3)}), +{e(T)[0]:.1f} to +{e(T)[-1]:.1f} eV | in the hollow between three atoms every time, −{-e(S)[-1]:.1f} to −{-e(S)[0]:.1f} eV", readme, n(S) == [3] * 5)
say('from all five starting points I tried', page, n(S) == [3] * 5)
raise SystemExit(f'{bad} wrong' if bad else print('every number matches'))
