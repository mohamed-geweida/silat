# Test cases

Ready-made cases for the demo (`python scripts/demo_real.py`). Each `case_NN` folder holds one found person and that
person's real family. The other families come from the demo's **Add random family** button.

How to run a case:

1. Drag `found_person.jpg` into the *Found person* box.
2. In *Families to search*, drag `family/father_*.jpg` into *Father photos*, `family/mother_*.jpg` into *Mother photos*
   and `family/sibling_*.jpg` into *Sibling photos*.
3. Click **Add random family** a few times (up to 7) to add families that are not the right one.
4. Click **Search families** and see where the case's family lands.

`metadata.txt` lists the genders, if you want to try the gender filter (leave them as *unknown* to skip it).

The faces come from the FIW research dataset (validation families the encoder never trained on). Research use only.
Results are candidates to check, never a match.
