#!/usr/bin/env bash

set -euxo pipefail

# Install
sudo apt-get update
sudo apt-get install -y \
  build-essential \
  cmake \
  git \
  libdb5.3-dev \
  libhwloc-dev \
  libncurses-dev \
  libpam0g-dev \
  libssl-dev \
  libsystemd-dev \
  libtirpc-dev \
  libxext-dev \
  pkgconf

# Build or restore
CACHE_ARCHIVE="${SCHEDULER_CACHE_ARCHIVE:-}"
if [ -n "${CACHE_ARCHIVE}" ] && [ -f "${CACHE_ARCHIVE}" ]; then
  sudo tar -xzf "${CACHE_ARCHIVE}" -C /opt
else
  git init /tmp/sge
  cd /tmp/sge
  git fetch --depth 1 https://github.com/daimh/sge.git 61a6bde98b2e11ec12ff065c2b15ef39085e34a2
  git checkout --detach FETCH_HEAD

  cmake -S . -B build -DCMAKE_INSTALL_PREFIX=/opt/sge

  cmake --build build -j"$(nproc)"
  sudo cmake --install build

  if [ -n "${CACHE_ARCHIVE}" ]; then
    sudo tar -czf "${CACHE_ARCHIVE}" -C /opt sge
    sudo chown "$(id -u):$(id -g)" "${CACHE_ARCHIVE}"
  fi
fi

# Configure
SGE_HOSTNAME="sge"
IP_ADDRESS="$(hostname -I | awk '{print $1}')"

sudo hostname "${SGE_HOSTNAME}"

sudo sed -i "/${IP_ADDRESS}/d" /etc/hosts

echo "${IP_ADDRESS} ${SGE_HOSTNAME}" | sudo tee -a /etc/hosts

test "$(hostname -f)" = "${SGE_HOSTNAME}"

sudo useradd -r -d /opt/sge sge || true
sudo chown -R sge /opt/sge

cd /opt/sge

sudo sh -c 'yes "" | ./install_qmaster'
sudo sh -c 'yes "" | ./install_execd'

sudo env \
  SGE_ROOT=/opt/sge \
  SGE_CELL=default \
  /opt/sge/bin/lx-amd64/qconf \
  -as "$(hostname -f)"

SCHED_CONF="$(mktemp)"
sudo env \
  SGE_ROOT=/opt/sge \
  SGE_CELL=default \
  /opt/sge/bin/lx-amd64/qconf \
  -ssconf > "${SCHED_CONF}"
sed -i \
  -e 's/^schedule_interval[[:space:]].*/schedule_interval 0:0:1/' \
  "${SCHED_CONF}"
sudo env \
  SGE_ROOT=/opt/sge \
  SGE_CELL=default \
  /opt/sge/bin/lx-amd64/qconf \
  -Msconf "${SCHED_CONF}"
rm "${SCHED_CONF}"

echo "/opt/sge/bin/lx-amd64" >> "$GITHUB_PATH"
echo "SGE_ROOT=/opt/sge" >> "$GITHUB_ENV"
echo "SGE_CELL=default" >> "$GITHUB_ENV"
