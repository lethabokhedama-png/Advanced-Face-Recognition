Option 1: Exit Ubuntu and re-bind on login
Exit Ubuntu first:
Bash
exit
In Termux (not inside Ubuntu), run:
Bash
proot-distro login ubuntu --bind /storage/emulated/0:/root/termux-shared
✅ This will start Ubuntu with /storage/emulated/0 available at /root/termux-shared.
Then inside Ubuntu:
Bash
cd ~/termux-shared/Advanced-Face-Recognition
Option 2: Copy your project into Ubuntu
If you don’t want to bind every time:
Bash
# In Termux, outside Ubuntu
cp -r /storage/emulated/0/Advanced-Face-Recognition ~/ubuntu-projects/
Then log into Ubuntu:
Bash
proot-distro login ubuntu
cd ~/ubuntu-projects/Advanced-Face-Recognition
This works, but edits in Ubuntu won’t automatically appear in your Termux folder unless you copy back.
Basically: Option 1 is preferred if you want live access to /storage/shared inside Ubuntu.
If you want, I can write a one-liner setup so every time you open Ubuntu, your Termux shared folder is already accessible and ready to go. Do you want me to do that?

start venv with

source venv/bin/activate

and stop with 

deactivate 
