# NVIDIA P2P on a Dell Precision 5820 with two RTX 3090s: working notes

These are the step-by-step notes from the machine the recipe was measured on, kept as written. They
are specific to that machine (BIOS, slots, card models, driver version) and are here as a worked
example, not as a general guide; for that see
[how-to-enable-p2p-on-nvidia-gpus](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus).
The helper scripts the notes mention under `~/nvidia_p2p/` (the MMIO High USB stick, the VBIOS flash
script, the copy and NCCL tests) are not included in this repository. Changing hidden BIOS values and
flashing a VBIOS can leave a machine or card unbootable; the notes record what was done here, at the
owner's risk.

---

# NVIDIA P2P for 2x RTX 3090 — steps for this machine

State on 2026-12-15: INSTALLED AND WORKING. Both cards 32 GB BAR1, P2P OK.
Sections 1-3 are done; test results are in section 4.

- Host: Ubuntu 26.04.1, kernel 7.0.0-48-generic, Xeon W-2245, Secure Boot off
- Installed driver (Ubuntu packages, open flavour): 595.112.07
- Source: `~/nvidia_p2p/aikitoria`, local branch `595.112.07-p2p`
  = NVIDIA tag `595.112.07` + aikitoria's P2P commit (97fdda09, cherry-picked from `595.71.05-p2p`)
- Built modules: `~/nvidia_p2p/aikitoria/kernel-open/*.ko`
- Build log: `~/nvidia_p2p/build.log`; aikitoria's own readme: `README-aikitoria-p2p.md`

## 0. Version matching (the rule)

Kernel modules and userspace libraries must be the exact same version.

    cat /proc/driver/nvidia/version                       # loaded kernel module
    nvidia-smi --query-gpu=driver_version --format=csv    # userspace
    modinfo -F version ~/nvidia_p2p/aikitoria/kernel-open/nvidia.ko   # patched build

All three must print the same number (595.112.07 today). The guide says to
downgrade the driver to an aikitoria branch version; here the patch was ported
up to the installed version instead, so nothing needs reinstalling.

## 1. BIOS (done 2026-12-15)

- Above 4G Decoding: on
- Resizable BAR: on
- Secure Boot: already off

Check after reboot — both must say `size=32G` (today they say 256M):

    sudo lspci -vv -s 4f:00.0 | grep 'Region 1'
    sudo lspci -vv -s bd:00.0 | grep 'Region 1'

Do not go further until this shows 32G. Without it the patched driver has no
large BAR1 to map and P2P will not work.

### Blockers found 2026-12-15 (read-only check)

- GPU0 4F:00.0 (Founders Edition, VBIOS 94.02.32.00.02): advertises BAR1 sizes
  up to 256 MB only (resize mask 0x1c0). Needs a ReBAR-capable VBIOS from
  NVIDIA's official FE resizable BAR update tool.
- GPU1 BD:00.0 (Dell OEM, VBIOS 94.02.59.00.D6): already advertises up to 32 GB
  (mask 0xffc0). No VBIOS change needed.
- Dell Precision 5820, BIOS 2.50.1: firmware gives each GPU's root bus a 4 GB
  64-bit window. A 32 GB BAR cannot fit unless a BIOS setting enlarges it.

Recheck after any BIOS/VBIOS change:

    cat /sys/bus/pci/devices/0000:{4f,bd}:00.0/resource1_resize   # want ffc0 for both
    journalctl -k -b | grep -E 'pci_bus 0000:(4e|bc): root bus resource.*0x38'
    # each window must span more than 32 GB (0x800000000)

### BIOS option search, 2026-12-15

- Dell exposes no Resizable BAR option on the 5820 and says none is planned.
- "Memory Map IO above 4GB" is the only visible related option (F2, System Configuration).
- Hidden option: "MMIO High Granularity Size" (64G needed), set from a UEFI shell:
  https://github.com/skipzx-lab/precision-5820-arc-b60-large-bar
  Its offset is confirmed for BIOS 2.51.1 only; this machine runs 2.50.1.
  This machine also has 4 GB windows, where that guide expects 1 GB.
  Do NOT write it until the offset is confirmed for the installed BIOS.

### Hidden BIOS setting: plan (supersedes the "do NOT write" note above)

Two 5820 owners report the same variable and offset on either side of our BIOS
2.50.1: 2.41.0 and 2.51.1. SocketCommonRcConfig, offset 0x4, 2 bytes, 3 = 64G.
Not confirmed on 2.50.1 itself, so the read step decides.

1. F2: "Memory Map IO above 4GB" on, Secure Boot off. Save. Do this FIRST:
   one owner found that saving in Setup later resets the hidden value.
2. FAT32 stick, then: ~/nvidia_p2p/mmioh-usb/linux/make-usb.sh /media/$USER/<stick>
3. F12, boot the stick under UEFI Boot, run: mmioh-read.nsh
   Expected here: base 0, size 1 (= 4G, matching our 4 GB windows).
   The guide expects size 0; anything other than 0/1 here: stop, do not write.
4. Size 1: run mmioh-set.nsh, must read back 0x0003, then: reset
   Size 0: stop and ask; it does not match the 4 GB windows Linux sees.
5. Undo: setup_var.efi SocketCommonRcConfig:0x4(2)=0x1 (the original value).
   mmioh-undo.nsh writes 0, not 1. If it will not boot: unplug, clear CMOS.
6. Back in Linux each GPU window should be 64 GB (recheck commands above).

### DONE 2026-12-15 21:01: hidden setting written, windows are now 64 GB

Read base 0 / size 1, wrote 3; Linux shows 64 GB windows on 4e and bc.
Do not save in F2 Setup afterwards; if it reverts, redo the USB stick step.

Cards were swapped the same day. This replaces the card details above:
- GPU0 4F:00.0 = EVGA 3090, VBIOS 94.02.42.C0.02, BAR1 up to 32 GB. Ready.
- GPU1 BD:00.0 = Founders Edition, VBIOS 94.02.32.00.02, BAR1 max 256 MB.
  STILL NEEDS NVIDIA's Resizable BAR VBIOS update before P2P can work.

### Founders Edition VBIOS update from Linux (prepared, not run)

    sudo cp ~/nvidia_p2p/vbios/custom.cfg /boot/grub/custom.cfg
    sudo grub-reboot vbios-update && sudo reboot
    # in text mode, log in, then:
    sudo bash ~/nvidia_p2p/vbios/flash-fe.sh --check     # backup only
    sudo bash ~/nvidia_p2p/vbios/flash-fe.sh             # backup, then NVIDIA's updater
    sudo poweroff                                       # then power on normally
    # afterwards: sudo rm /boot/grub/custom.cfg

Check: resource1_resize for bd:00.0 ends in ffc0, and both cards log
"gpu_unlock: unlocked". Avoid suspend until tested with a 32 GB BAR1.
The NVIDIA updater has no known restore function; putting a backup back would
need another tool.

### DONE 2026-12-15 21:21: Founders Edition VBIOS updated

bd:00.0 now advertises BAR1 up to 32 GB (mask ffc0) and gpu_unlock still
unlocks both cards. The version string still reads 94.02.32.00.02.
Old VBIOS backups: vbios/backup-FE-*.rom
/boot/grub/custom.cfg is kept as a rescue entry (text mode, no NVIDIA driver).

## 2. Kernel command line (SKIP while VT-d is off)

Checked 2026-12-15: no DMAR table and no IOMMU in /sys/class/iommu, so nothing
translates DMA and the options below would do nothing. Only needed if VT-d is
ever turned on in the BIOS.


Edit `/etc/default/grub`, keeping what is already there:

    GRUB_CMDLINE_LINUX_DEFAULT="quiet splash gpu_unlock.targets=all intel_iommu=on iommu=pt"

Then:

    sudo update-grub
    sudo reboot
    cat /proc/cmdline          # confirm both options are present

(Intel CPU, so `intel_iommu=on`, not `amd_iommu=on`.)

## 3. Install the patched modules (done 2026-12-15)

Stock modules are in `/lib/modules/$(uname -r)/kernel/nvidia-595-open/`.
depmod's search order on this box is `updates ubuntu built-in`, so installing
into `updates/` overrides the stock modules without deleting them.

    cd ~/nvidia_p2p/aikitoria
    sudo make modules_install -j$(nproc) INSTALL_MOD_DIR=updates/nvidia-p2p
    sudo depmod -a
    modinfo -F filename nvidia     # must point at .../updates/nvidia-p2p/nvidia.ko
    sudo update-initramfs -u -k $(uname -r)
    sudo reboot

Do not use the repo's `install.sh`: it rmmods the live driver under the
desktop session and installs to a path that does not override Ubuntu's copy.

## 4. Verify

    cat /proc/driver/nvidia/version     # 595.112.07
    modinfo -F filename nvidia          # updates/nvidia-p2p
    nvidia-smi                          # both 3090s, no version-mismatch error
    nvidia-smi topo -p2p r              # GPU0<->GPU1 should be OK (was not before)
    sudo dmesg | grep -i -E 'nvrm|xid'  # no new errors

For NCCL / vLLM / PyTorch multi-GPU: `export NCCL_P2P_LEVEL=SYS` (the two
cards are on different root ports, 4F and BD; try `PHB` if SYS is refused).

### Results 2026-12-15 (test/copy_test.py, test/nccl_test.py)

- Direct copies bit-exact both ways, up to 4 GB; no Xid errors.
- 0->1 5.19 GB/s, 1->0 6.59 GB/s (via host RAM: 4.20 / 4.29). Limit: GPU1 is x8 Gen3.
- NCCL default does NOT use P2P here (picks SHM). It needs NCCL_P2P_LEVEL=SYS:
  all-reduce 1 GiB 3.97 -> 5.16 GB/s, 4 KiB 47.8 -> 41.9 us.
- Suspend/resume with the 32 GB BAR1 is untested.

## 5. Roll back

    sudo rm -r /lib/modules/$(uname -r)/updates/nvidia-p2p
    sudo depmod -a
    sudo update-initramfs -u -k $(uname -r)
    sudo reboot

The stock Ubuntu modules were never removed, so this restores them.

## 6. After updates

The guide's DKMS warning does not apply as written: this machine uses Ubuntu's
prebuilt `linux-modules-nvidia-595-open-*` packages, not DKMS for nvidia.

- New kernel: the patched modules exist only for the kernel they were built
  on. The new kernel boots with stock modules (P2P silently off). Rebuild:

      cd ~/nvidia_p2p/aikitoria
      make clean && make modules -j$(nproc)
      # then section 3

- New driver version (e.g. 595.112.13): userspace moves, the patched modules
  in `updates/` stay at the old version and still win -> version mismatch,
  nvidia-smi fails. Either roll back (section 5) or re-port:

      cd ~/nvidia_p2p/aikitoria
      git fetch nvidia --tags
      git checkout -b <NEWVER>-p2p <NEWVER>
      git cherry-pick 97fdda09
      make clean && make modules -j$(nproc)
      # then section 3

  To avoid surprises, hold the driver:

      sudo apt-mark hold nvidia-driver-595-open linux-modules-nvidia-595-open-generic-hwe-26.04

## Open items

- `gpu-unlock-dkms` (loads before nvidia, `gpu_unlock.targets=all`) — not
  tested together with the patched driver.
- aikitoria's "Experimental" commit becbb565 (faster cudaHostRegister for 1G
  pages) is not included; not needed for P2P.
