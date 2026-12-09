$py = "C:\Users\wlc\miniconda3\envs\lerobot\python.exe"
cd C:\Users\wlc\Documents\deepseek-harness\default-workspace\so101-arm
& $py -m so101arm.agent_loop --move

& $py -m so101arm.teleop
& $py -m so101arm.loop_ui --move 

& $gr -m so101arm.serve_vlm --port 8766

& $py -m so101arm.planner --run --instruction "pick up the red block and place it on the yellow block"

& $py -m so101arm.teleop_basic --seconds 120