# AgiBot A3 X30 preview

Source snapshot for [Navi #472](https://github.com/4paradigm/phanthymotus/pull/472) and [Driver #717](https://github.com/4paradigm/phanthymotus-driver/pull/717).
This directory is outside the default runtime. The preview uses dry-run servo feedback only.
No production configuration, deployment credentials or field logs are included.

These files overlay plugins/navi in the pinned preview image. The image supplies the other
plugin dependencies. The canvas uses chest RGB for VOP and visual_depth. The receiver checks
feedback readiness and session continuity. Timing and parking changes are isolated here
so the default navigation card remains unchanged. Native22 is the reference for DeskSession.

## Offline verification

Run `python check_wire.py` in this directory. The test uses synthetic timestamps and a mock publisher.
The two snapshots use the same leg30.py. The wire carries body vx, vy and wz on
`/a3_016_verify/leg30/state/odom`. The frame pair odom to base_link and the source clock
still need hardware verification. No claim of continuous delivery on hardware or physical stopping.

Local X30 regression run included 51 tests and six simulated scenarios covering arrival,
odometry loss, stall, cancellation, foreground obstruction and stationary recheck.
The full operator harness is external to this source snapshot.

Base image ID `sha256:3a0e1160842e634cb5a6ec730c93664fde0e5ea045b9f06623af38dd3f4afc14`
Local session bundle SHA-256 `2ae0afc75446045c2ef0c18c5f45ccae4b99a2cd3cce5dda1165bd74c2c6fa62`
