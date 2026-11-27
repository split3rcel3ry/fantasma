"""Persistent, explicit investigation goals for interactive sessions."""
from copy import deepcopy
import json
from fantasma.agents.tools import Tool

# Bookkeeping kept out of the model's goal briefing.
INTERNAL = ('updates', 'limits', 'runs', 'elapsed_s', 'spent_start', 'claimed', 'review_attempts', 'mode')

# Injected while a goal is ACTIVE so the investigator pursues it like an adversary,
# not a scanner — and keeps pivoting instead of concluding at the first wall.
_ATTACKER_MINDSET = (
    '\nPURSUE THIS LIKE AN ATTACKER, NOT A SCANNER:\n'
    '- Work the attack chain, not isolated checks: map the reachable surface, find a way in, '
    'then from any access ask what it unlocks next and chain it toward the goal. A reachable '
    'service or a weakness that is merely present is not the goal — demonstrated access or impact is.\n'
    '- Do not stop at a wall. If one vector is blocked, go around it, above it, below it: try other '
    'services, parameters, versions, endpoints, auth and session paths, encodings, and misconfigurations. '
    'Enumerate alternatives and take the next one.\n'
    '- When the tools are not enough, write code: custom requests, enumeration across hosts, parsing output '
    'for secrets or trust relationships, auth/credential tests. Follow every interesting thread fully before moving on.\n'
    '- Never answer "nothing found" while any criterion is open and an untried vector remains, and never repeat an '
    'identical failed attempt — change an input or the technique.\n'
    '- Mark the goal BLOCKED only when progress needs something that only the user can grant (authorization for a new '
    'in-scope host, credentials, out-of-band access) — never for a technical dead end you can route around. '
    'Staying inside the authorized scope is the one hard wall; out-of-scope hosts are never touched.')


def format_duration(seconds):
    seconds = int(max(0, seconds))
    if seconds < 3600:
        return f'{seconds // 60}m' if seconds >= 60 else f'{seconds}s'
    return f'{seconds // 3600}h{seconds % 3600 // 60:02d}m'


class InvestigationGoal:
    def __init__(self, on_change=None, reviewer=None):
        self.data = None
        self.on_change = on_change
        self.reviewer = reviewer
        self.max_reviews = 3
        self._reviewing = False

    def changed(self):
        if self.on_change:
            self.on_change()

    def restore(self, data):
        self.data = deepcopy(data) if isinstance(data, dict) else None
        if self.data and self.data.get('status') == 'active':
            self.data['status'] = 'paused'
            self.data['progress'] = 'Session restored; waiting for the user to resume.'

    def create(self, objective, criteria, plan=None, limits=None, status='active'):
        if self.data and self.data['status'] != 'complete':
            return {'error': 'A goal already exists. Ask the user to clear or replace it.'}
        if (not isinstance(objective, str) or not objective.strip() or len(objective) > 4000
                or not isinstance(criteria, list) or not 1 <= len(criteria) <= 10
                or any(not isinstance(c, str) or not c.strip() or len(c) > 1000 for c in criteria)):
            return {'error': 'Provide an objective (1–4000 characters) and 1–10 nonempty completion criteria (up to 1000 characters each).'}
        plan = [str(step).strip()[:500] for step in (plan or []) if str(step).strip()][:10]
        self.data = dict(objective=objective, criteria=list(criteria), plan=plan, status=status,
                         progress='', evidence='', updates=[], claimed=[],
                         limits=dict(limits or {}), runs=0, elapsed_s=0.0, spent_start=None)
        self.changed()
        return self.snapshot()

    def propose(self, objective, criteria, plan, limits=None):
        """A planned goal waiting for the user's approval; nothing runs until approve()."""
        self.data = None
        return self.create(objective, criteria, plan, limits, status='proposed')

    def approve(self):
        if not self.data or self.data['status'] != 'proposed':
            return False
        self.data.update(status='active', progress='Approved by the user; starting.')
        self.changed()
        return True

    def pause(self, reason):
        if self.data and self.data['status'] == 'active':
            self.data.update(status='paused', progress=reason)
            self.changed()

    def resume(self):
        if not self.data or self.data['status'] in ('complete', 'proposed'):
            return False
        self.data['status'] = 'active'
        self.data['review_attempts'] = 0
        self.changed()
        return True

    def snapshot(self):
        result = deepcopy(self.data)
        if result and 'review' in result:
            packet = result['review'].pop('observations', [])
            result['review']['observation_count'] = len(packet)
        return result

    def briefing(self):
        if not self.data:
            return 'No persistent goal. Follow the current user request.'
        return ('INVESTIGATION GOAL (does not grant target authorization):\n'
                + json.dumps({k: v for k, v in self.snapshot().items() if k not in INTERNAL}, ensure_ascii=False)
                + '\nOnly an active goal authorizes continued pursuit. Respect scope and user steering. '
                  'Use update_goal to record concrete progress, mark blocked when a prerequisite is missing, '
                  'or request completion only when every criterion is met, citing evidence. An independent reviewer must approve completion; address its feedback. Do not invent success. '
                  'Follow the plan, adapting it when evidence says so, and pass criteria_met with the zero-based indexes you believe are satisfied.'
                + (_ATTACKER_MINDSET if self.data.get('status') == 'active' else ''))

    def criterion_states(self):
        """Per criterion: 'verified' (reviewer), 'claimed' (investigator) or 'open'."""
        if not self.data:
            return []
        verified = {row['index'] for row in (self.data.get('review') or {}).get('criteria', []) if row.get('met')}
        claimed = set(self.data.get('claimed') or [])
        return ['verified' if i in verified else 'claimed' if i in claimed else 'open'
                for i in range(len(self.data['criteria']))]

    def panel(self, spent=None):
        """Human-readable goal view for /goal and the inspector's Goal tab."""
        if not self.data:
            return ('No goal set.\n\n/goal set OBJECTIVE plans criteria and steps for your approval, then works '
                    'until they are met.\nOptions: --time 2h · --spend 5 · --checkin 5 (runs between check-ins, 0 = never) · --skip-plan')
        d = self.data
        limits = d.get('limits') or {}
        marks = {'verified': '☑', 'claimed': '◐', 'open': '☐'}
        states = self.criterion_states()
        lines = [f'GOAL · {d["status"].upper()}', d['objective'], '']
        done = sum(state == 'verified' for state in states)
        lines.append(f'Criteria ({done}/{len(states)} verified · ☑ verified by reviewer · ◐ claimed by agent · ☐ open)')
        lines += [f'  {marks[state]} {i + 1}. {text}' for i, (state, text) in enumerate(zip(states, d['criteria']))]
        if d.get('plan'):
            lines += ['', 'Plan'] + [f'  {i + 1}. {step}' for i, step in enumerate(d['plan'])]
        time_limit = limits.get('time_s')
        budget = f'{format_duration(d.get("elapsed_s", 0))}' + (f' of {format_duration(time_limit)}' if time_limit else '')
        lines += ['', f'Runs {d.get("runs", 0)} · active time {budget}'
                  + (f' · spend ${spent:.4f}' + (f' of ${limits["spend"]:.2f}' if limits.get('spend') else '') if spent is not None else '')
                  + (f' · check-in every {limits["checkin"]} runs' if limits.get('checkin') else ' · no check-ins')]
        if d.get('progress'):
            lines += ['', 'Latest progress', '  ' + d['progress']]
        if d.get('evidence'):
            lines += ['', 'Evidence', '  ' + d['evidence']]
        review = d.get('review')
        if review:
            lines += ['', f'Reviewer: {"approved" if review.get("approved") else "more work needed"}', '  ' + str(review.get('feedback', ''))]
        if d.get('updates'):
            lines += ['', 'Recent updates'] + [f'  · {u.get("status")}: {u.get("progress", "")[:200]}' for u in d['updates'][-5:]]
        controls = {'proposed': '/goal approve to start · /goal revise WHAT TO CHANGE · /goal clear',
                    'active': 'Type to steer · /goal pause (or Ctrl+C) · /goal clear',
                    'paused': '/goal resume · /goal revise WHAT TO CHANGE · /goal clear',
                    'blocked': '/goal resume after fixing the blocker · /goal clear',
                    'complete': '/goal set OBJECTIVE for a new goal · /goal clear'}
        lines += ['', controls.get(d['status'], '')]
        return '\n'.join(lines)

    async def create_tool(self, data):
        return self.create(data.get('objective'), data.get('criteria'))

    async def get_tool(self, data):
        return {'goal': self.snapshot()}

    async def update_tool(self, data):
        if self._reviewing:
            return {'error': 'Completion review is in progress; wait for its result.'}
        if not self.data or self.data['status'] != 'active':
            return {'error': 'No active goal. Only the user can resume a paused or blocked goal.'}
        status, progress, evidence = data.get('status'), data.get('progress'), data.get('evidence', '')
        claimed = data.get('criteria_met')
        if claimed is not None:
            if not isinstance(claimed, list) or any(type(i) is not int or not 0 <= i < len(self.data['criteria']) for i in claimed):
                return {'error': f'criteria_met must list zero-based criterion indexes below {len(self.data["criteria"])}.'}
            self.data['claimed'] = sorted(set(claimed))
        if (status not in ('active', 'blocked', 'complete') or not isinstance(progress, str)
                or not progress.strip() or len(progress) > 4000 or not isinstance(evidence, str) or len(evidence) > 8000):
            return {'error': 'Provide active/blocked/complete status, progress (1–4000 characters), and optional evidence (up to 8000 characters).'}
        if status == 'complete' and not evidence.strip():
            return {'error': 'Completion requires evidence addressing the completion criteria.'}
        if status == 'complete':
            if self.reviewer is None:
                self.pause('Independent goal reviewer unavailable; completion was not accepted.')
                return {'error': 'Completion requires independent review.', 'goal': self.snapshot()}
            current = self.data
            if current.get('review_attempts', 0) >= self.max_reviews:
                self.pause('Goal review limit reached; inspect reviewer feedback before resuming.')
                return {'error': 'Goal review limit reached.', 'goal': self.snapshot()}
            current['review_attempts'] = current.get('review_attempts', 0) + 1
            self.changed()
            self._reviewing = True
            try:
                verdict = await self.reviewer(deepcopy(current), {'progress': progress, 'evidence': evidence})
            except Exception as exc:
                self.pause('Goal review failed; completion was not accepted.')
                return {'error': f'Goal review failed: {exc}', 'goal': self.snapshot()}
            finally:
                self._reviewing = False
            if self.data is not current or current['status'] != 'active':
                return {'error': 'Goal changed or paused during review; verdict not applied.'}
            current['review'] = verdict
            if verdict.get('approved') is not True:
                current.update(progress='Reviewer requested more work: ' + verdict['feedback'], evidence=evidence)
                if current['review_attempts'] >= self.max_reviews:
                    self.pause('Goal review limit reached: ' + verdict['feedback'])
                self.changed()
                return self.snapshot()
        update = dict(status=status, progress=progress, evidence=evidence)
        self.data.update(update)
        self.data['updates'] = (self.data['updates'] + [update])[-20:]
        self.changed()
        return self.snapshot()

    def tools(self):
        return [
            Tool(name='create_goal', category='memory', handler=self.create_tool,
                 description='Create a persistent autonomous investigation goal ONLY when the user explicitly requests a goal or continued pursuit. Never infer one from a greeting or ordinary question. Does not change scope.',
                 parameters={'type': 'object', 'properties': {
                     'objective': {'type': 'string'}, 'criteria': {'type': 'array', 'items': {'type': 'string'}}},
                     'required': ['objective', 'criteria']}),
            Tool(name='get_goal', category='memory', handler=self.get_tool,
                 description='Inspect the investigation goal, completion criteria, status, progress, and evidence.',
                 parameters={'type': 'object', 'properties': {}}),
            Tool(name='update_goal', category='memory', handler=self.update_tool,
                 description='Record concrete progress or mark the active goal blocked or complete. Complete submits evidence to an independent reviewer; rejected completion stays active with feedback. Only the user may resume a paused/blocked goal.',
                 parameters={'type': 'object', 'properties': {
                     'status': {'type': 'string', 'enum': ['active', 'blocked', 'complete']},
                     'progress': {'type': 'string'}, 'evidence': {'type': 'string'},
                     'criteria_met': {'type': 'array', 'items': {'type': 'integer'},
                                      'description': 'Zero-based indexes of criteria you believe are now met'}},
                     'required': ['status', 'progress']})]
