#!/bin/sh
cd "$(dirname "$0")" || exit 1
mkdir -p outputs "$HOME/研究数据/icu_world_model/_work/independent_check_tmp"
for f in 01_structure_logic 02_reference_numbers 03_distributions 04_mimic_key_columns 05_eicu_key_columns 06_mimic_all_columns; do
  /usr/bin/python3 -u "$f.py" > "outputs/$f.out" 2>&1; echo "退出码 $?" >> "outputs/$f.out"
done
/usr/bin/python3 -u 07_eicu_all_columns.py state labs action static outcome cohort diag > outputs/07_eicu_all_columns.out 2>&1; echo "退出码 $?" >> outputs/07_eicu_all_columns.out
/usr/bin/python3 -u 08_v07_changes.py > outputs/08_v07_changes.out 2>&1; echo "退出码 $?" >> outputs/08_v07_changes.out
