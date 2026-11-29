# adapted from rnoro/deployment:deployment/policy/policy/__main__.py @ 91b178b
# changes: the common arguments come from policy_deploy.contracts.process_args (--station optional, default
# deployment/policy_deploy/station.yaml); logging set up here; 2026-11-29: --gripper regular|teleop (the launcher
# passes policy_deploy run's --regular | --teleop; kind diffusion refuses to load without it)
"""`python -m policy_deploy.policy [--station FILE] [--session DIR] [--ready-file FILE] [--mock]
[--gripper regular|teleop]` (STRUCTURE.md 2.6, 5)."""

from __future__ import annotations

import sys
from typing import Sequence

from policy_deploy.contracts.process_args import ProcessArgs, setup_logging


def main(argv: Sequence[str] | None = None) -> int:
    from policy_deploy.policy.gripper_map import CHOICES

    def gripper_arg(p) -> None:
        p.add_argument("--gripper", choices=CHOICES, default=None,
                       help="the gripper map (config/policy.yaml gripper_maps); required for kind diffusion")

    args, ns = ProcessArgs.parse("policy", argv, description="the policy process (C4 server)", extra=gripper_arg)
    setup_logging()
    from policy_deploy.policy.app import PolicyApp            # after logging is set up
    return PolicyApp(args, gripper=ns.gripper).run()


if __name__ == "__main__":
    sys.exit(main())
