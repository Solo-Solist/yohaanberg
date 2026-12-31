"""Commands that the schedule (``config/schedule.yaml``) or a person starts.

``main`` returns the exit code: 0 done, 1 something is wrong and the job has sent a message
that says what, ``WAIT`` start it again in a few minutes. Anything else: it broke off.
"""

WAIT = 3
BROKE = 70
