"""List or view saved interactive sessions and pipeline checkpoints, read-only."""
from fantasma.commands.base import Arg, register
from fantasma.memory.interactive_sessions import InteractiveSessionStore, digest


def _show_session(identifier, full):
    store = InteractiveSessionStore()
    try:
        data = store.load(identifier)
    except ValueError as exc:
        print(exc)
        return
    view = digest(data, full=full)
    goal = view.get('goal') or {}
    print(f"Session {view['id']}  ({view['status']})  updated {view['updated_at']}")
    print(f"Scope: {', '.join(view['scope']) or '(no scope)'}")
    print(f"Cost: ${view['cost']:.4f} / budget {view['budget']}   "
          f"history entries: {view['history_entries']}   findings: {view['finding_count']}")
    if goal:
        print(f"\nGoal [{goal.get('status')}]: {goal.get('objective')}")
        if goal.get('progress'):
            print(f"  progress: {goal['progress']}")
        for crit in goal.get('criteria') or []:
            print(f"  - {crit}")
        for step in goal.get('plan') or []:
            print(f"  plan: {step}")
    if view['journal']:
        print("\nJournal:")
        for entry in view['journal']:
            line = entry.get('conclusion') or entry.get('question') or ''
            print(f"  [{entry.get('status', '')}] {line}")
            if full and entry.get('next_step'):
                print(f"      next: {entry['next_step']}")
    if view['observations']:
        print("\nRecent tool calls:")
        for obs in view['observations']:
            print(f"  {obs.get('name')} [{obs.get('status')}] -> {obs.get('output', '')}")
    if view['findings']:
        print("\nFindings:")
        for finding in view['findings']:
            print(f"  {finding}")
    print("\n(read-only view) Resume: fantasma full --resume-session " + str(view['id']))


def _show_checkpoint(scan_id, full):
    from fantasma.memory.checkpoint import load_checkpoint, checkpoint_digest
    from fantasma.memory.store import PersistentMemory
    store = PersistentMemory()
    try:
        cp = load_checkpoint(store, scan_id=int(scan_id))
    finally:
        store.close()
    if cp is None:
        print(f"No checkpoint found for scan_id {scan_id}.")
        return
    v = checkpoint_digest(cp, full=full)
    name = f" \"{v['run_name']}\"" if v['run_name'] else ''
    print(f"Checkpoint scan {v['scan_id']}{name}  ({v['pipeline_mode']})  phase: {v['phase']}")
    print(f"Completed phases: {', '.join(v['phase_completed']) or '(none)'}")
    print(f"Cost: ${v['cost_spent']:.4f} / budget {v['budget']}   agents: {v['num_agents']}")
    if v['direct_targets']:
        print(f"Direct targets: {', '.join(v['direct_targets'])}")
    print(f"Programs ({v['program_count']}): {', '.join(v['programs']) or '(none)'}")
    print(f"Domains: {v['domain_count']}  ({', '.join(v['domains'][:10])}{' ...' if v['domain_count'] > 10 else ''})")
    if v['targets_scanned']:
        print(f"Scanned: {', '.join(v['targets_scanned'])}")
    print(f"Shared-memory entries: {v['entry_count']}   findings: {v['finding_count']}")
    if v['findings']:
        print("\nFindings:")
        for finding in v['findings']:
            print(f"  {finding}")
    if full and v.get('assignment_context'):
        print(f"\nAssignment context:\n{v['assignment_context']}")
    print(f"\n(read-only view) Resume: fantasma full --resume-scan {v['scan_id']}")


def _list_sessions():
    records = InteractiveSessionStore().list()
    if not records:
        print('No saved interactive sessions. Start one with fantasma.')
    else:
        for record in records:
            scope = ', '.join(record.get('scope', [])) or '(no scope)'
            print(f"{record['id']}  {record['updated_at']}  {record.get('status', 'idle')}  {scope}")
    print('\nView: fantasma sessions ID (read-only)   Checkpoints: fantasma sessions --checkpoints')
    print('Resume: fantasma full --resume-session ID (omit ID for latest)')


def _list_checkpoints():
    from fantasma.memory.checkpoint import list_checkpoints
    from fantasma.memory.store import PersistentMemory
    store = PersistentMemory()
    try:
        rows = list_checkpoints(store)
    finally:
        store.close()
    if not rows:
        print('No saved pipeline checkpoints (swarm/lab runs).')
        return
    for row in rows:
        name = f" {row['run_name']}" if row.get('run_name') else ''
        print(f"{row['scan_id']}{name}  {row.get('updated_at')}  {row.get('pipeline_mode')}/"
              f"{row.get('phase')}  domains={row.get('domains')} findings={row.get('findings')} "
              f"cost=${row.get('cost_spent', 0.0):.4f}")
    print('\nView: fantasma sessions SCAN_ID (read-only)')
    print('Resume: fantasma full --resume-scan SCAN_ID')


def _clone(src_id):
    from fantasma.memory.interactive_sessions import clone_session
    try:
        new_id = clone_session(src_id)
    except ValueError as exc:
        print(exc)
        return
    print(f"Cloned {src_id} -> {new_id} (original untouched)")
    print(f"Continue the clone: fantasma full --resume-session {new_id}")


@register(
    'sessions',
    'List, view (read-only) or clone saved interactive sessions and pipeline checkpoints',
    args=[
        Arg(('id',), {'nargs': '?',
                      'help': "Session ID (16-hex, or 'latest') or checkpoint scan_id (integer) to view read-only; omit to list"}),
        Arg(('--checkpoints',), {'action': 'store_true', 'help': 'List pipeline checkpoints (swarm/lab runs) instead of interactive sessions'}),
        Arg(('--full',), {'action': 'store_true', 'help': 'Show the full detail (journal/observations/plan, or all findings/domains)'}),
        Arg(('--clone',), {'metavar': 'SRC', 'help': "Copy a session (or 'latest') to a new id; the original is untouched"}),
    ],
)
async def run(args, orchestrator):
    identifier = getattr(args, 'id', None)
    full = getattr(args, 'full', False)
    if getattr(args, 'clone', None):
        _clone(args.clone)
    elif identifier:
        # An all-digit id is a checkpoint scan_id; otherwise an interactive session.
        if identifier.isdigit():
            _show_checkpoint(identifier, full)
        else:
            _show_session(identifier, full)
    elif getattr(args, 'checkpoints', False):
        _list_checkpoints()
    else:
        _list_sessions()
