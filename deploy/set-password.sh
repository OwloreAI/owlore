#!/bin/bash
# sudo bash set-password.sh: asks for the password of /admin, without showing it, and restarts the service.
set -eu
echo 'The password of /admin: 20 or more characters. Letters, digits and symbols, but no spaces, quotes or backslashes.'
while :; do
  read -rsp 'New password (nothing shows while you type): ' a; echo
  if [ ${#a} -lt 20 ]; then echo "Too short: it has ${#a} characters and needs 20. Try again."; continue; fi
  if LC_ALL=C; [[ ! $a =~ ^[!-~]+$ || $a == *[\"\'\\]* ]]; then echo 'It has a space, a quote, a backslash or an accented letter. Try again.'; continue; fi
  read -rsp 'Once more: ' b; echo
  [ "$a" = "$b" ] && break; echo 'The two are different. Try again.'
done
umask 077; printf 'ADMIN_PASSWORD=%s\n' "$a" > /etc/owlore.env
systemctl restart owlore; echo 'Saved. Open /admin with any user name and this password.'
