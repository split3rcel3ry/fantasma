"""List or view saved interactive sessions without creating models or tools."""
import json

from fantasma.commands.base import Arg, register
from fantasma.memory.interactive_sessions import InteractiveSessionStore, digest


def _show(identifier, full):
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


def _list():
    records = InteractiveSessionStore().list()
    if not records:
        print('No saved interactive sessions. Start one with fantasma.')
        return
    for record in records:
        scope = ', '.join(record.get('scope', [])) or '(no scope)'
        print(f"{record['id']}  {record['updated_at']}  {record.get('status', 'idle')}  {scope}")
    print('\nView: fantasma sessions ID (read-only)')
    print('Resume: fantasma full --resume-session ID (omit ID for latest)')


@register(
    'sessions',
    'List saved interactive sessions, or view one read-only with an ID',
    args=[
        Arg(('id',), {'nargs': '?', 'help': "Session ID (or 'latest') to view read-only; omit to list all"}),
        Arg(('--full',), {'action': 'store_true', 'help': 'Show the full journal, observations and goal plan'}),
    ],
)
async def run(args, orchestrator):
    identifier = getattr(args, 'id', None)
    if identifier:
        _show(identifier, getattr(args, 'full', False))
    else:
        _list()
