#!/bin/sh
# fetch_sources.sh - fetch the two upstream source trees this port
# builds against, at the exact revisions used for development.
#
# They are deliberately NOT vendored into this repository:
# both are large upstream projects with their own repositories
# and licenses (Circle: GPLv3, IchigoJam_BASIC: MIT), and
# pinning the revisions here keeps this repository limited to
# the port's own code while staying fully reproducible.
#
# After running this script, this directory contains:
#   circle/              (rsta2/circle, Circle 51.1.1)
#   ichigojam-firm/      (Canon-boy4 fork of the official
#                         IchigoJam/ichigojam-firm)
#   cardputerzero-basic/ (this port, already present)
# which is the layout cardputerzero-basic/Makefile expects.

set -e
cd "$(dirname "$0")"

CIRCLE_COMMIT=20bc3101116de089a9a6deb6d5d909725cbf26be
ICHIGOJAM_COMMIT=f9a6dd8c82984b9d45147c345b2e77faea76d8d4

if [ ! -d circle/.git ]; then
	git clone https://github.com/rsta2/circle.git circle
fi
git -C circle fetch origin "$CIRCLE_COMMIT" || true
git -C circle checkout "$CIRCLE_COMMIT"

# CPZ BASIC (stage 32): the chibi engine port's static buffers push the
# kernel BSS end (_end) to about 5.71 MB above the kernel start.  Circle's
# sysinit() silently halts (black screen, before any constructor) when
# _end exceeds MEM_KERNEL_END, which is derived from KERNEL_MAX_SIZE
# (default 2 MB).  circle/ is an untracked upstream tree, so the required
# increase to 6 MB is applied here, before ./makeall builds the libraries.
# See the comment at KERNEL_MAX_SIZE in circle/include/circle/sysconfig.h.
SYS_CONFIG_H=circle/include/circle/sysconfig.h
if grep -q '#define KERNEL_MAX_SIZE.*(2 \* MEGABYTE)' "$SYS_CONFIG_H"; then
	sed -i 's/^\(#define KERNEL_MAX_SIZE\).*(2 \* MEGABYTE)/\1\t\t(6 * MEGABYTE)/' "$SYS_CONFIG_H"
	echo "Applied CPZ BASIC KERNEL_MAX_SIZE patch to $SYS_CONFIG_H."
fi

if [ ! -d ichigojam-firm/.git ]; then
	git clone https://github.com/Canon-boy4/ichigojam-firm.git ichigojam-firm
fi
git -C ichigojam-firm fetch origin "$ICHIGOJAM_COMMIT" || true
git -C ichigojam-firm checkout "$ICHIGOJAM_COMMIT"

echo "Done. Circle and ichigojam-firm are at the pinned revisions."
