import argparse
import pathlib
import os
import time

import numpy as np

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting.utils.smpl import load_smplx_file, get_smplx_data_offline_fast

from rich import print

# 准备数据集并用 GMR 进行动作重定向
'''
把 SMPL-X 人体动作数据 (.npz)映射成 机器人关节轨迹（qpos），并：实时可视化、可选保存为机器人轨迹文件
    程序的整体流程可以抽象为：
        加载人体动作 → 对齐帧率 → 初始化重定向器 → 循环逐帧：
            人体姿态 → retarget → 机器人 qpos → 可视化
        最后：可选保存机器人轨迹数据到文件
    其中，核心步骤是 retarget，即将人体动作映射到机器人关节
'''

if __name__ == "__main__":    
    HERE = pathlib.Path(__file__).parent

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smplx_file",     # 输入的人体动作（SMPLX）
        help="SMPLX motion file to load.",
        type=str,
        # required=True,
        # default="/home/liao/ros_workbase/RL_workbase/GMR/motion_data/ACCAD/Male1General_c3d/General_A1_-_Stand_stageii.npz",
        # default="/home/liao/ros_workbase/RL_workbase/GMR/motion_data/ACCAD/Male1General_c3d/General_A2_-_Sway_stageii.npz",
        # default="/home/liao/ros_workbase/RL_workbase/GMR/motion_data/ACCAD/Male1General_c3d/General_A3_-_Swing_Arms_While_Stand_stageii.npz",
        # default="/home/liao/ros_workbase/RL_workbase/GMR/motion_data/ACCAD/Male1General_c3d/General_A4_-_Look_Around_stageii.npz",
        # default="/home/liao/ros_workbase/RL_workbase/GMR/motion_data/ACCAD/Male1General_c3d/General_A5_-_Pick_Up_Box_stageii.npz"

        
        # default="/home/liao/ros_workbase/RL_workbase/GMR/motion_data/ACCAD/Male1Running_c3d/Run_C24_-_quick_side_step_left_stageii.npz"
        # default="/home/liao/ros_workbase/RL_workbase/GMR/motion_data/ACCAD/Male2Running_c3d/C4_-_run_to_walk_a_stageii.npz"
        # default="/home/liao/ros_workbase/RL_workbase/GMR/motion_data/ACCAD/Male2Running_c3d/C4_-_run_to_walk_stageii.npz"
        # default="/home/liao/ros_workbase/RL_workbase/GMR/motion_data/ACCAD/Male2Running_c3d/C5_-_walk_to_run_stageii.npz"

        # 跑步动作 male 
        # default="/home/liao/ros_workbase/RL_workbase/GMR/motion_data/ACCAD/Male2Running_c3d/C3_-_run_stageii.npz"

        # 跑步动作 female  （ 跑姿太逆天 ）
        # default="/home/liao/ros_workbase/RL_workbase/GMR/motion_data/ACCAD/Female1Running_c3d/C3_-_Run_stageii.npz"

        # 行走动作
        default="/home/liao/ros_workbase/RL_workbase/GMR/motion_data/ACCAD/Female1Walking_c3d/B3_-_walk1_stageii.npz"

        # 跑步 → 跳跃 → 行走
        #efault="/home/liao/ros_workbase/RL_workbase/GMR/motion_data/ACCAD/Male1Walking_c3d/Male1_Cal_stageii.npz"
    )
    
    parser.add_argument(
        "--robot",  # 目标机器人类型
        choices=["unitree_g1", "unitree_g1_with_hands", "unitree_h1", "unitree_h1_2",
                 "booster_t1", "booster_t1_29dof","stanford_toddy", "fourier_n1", 
                "engineai_pm01", "kuavo_s45", "hightorque_hi", "galaxea_r1pro", "berkeley_humanoid_lite", "booster_k1",
                "pnd_adam_lite", "openloong", "tienkung", "fourier_gr3"],
        default="unitree_h1",
    )
    
    parser.add_argument(
        "--save_path",   # 是否保存重定向后的机器人轨迹
        default="/home/liao/ros_workbase/RL_workbase/GMR/h1_output/pkl_datas/h1_run_motion.pkl",
        help="Path to save the robot motion.",
    )
    
    parser.add_argument(
        "--loop",   # 是否循环播放重定向的动作 
        default=False,
        action="store_true",
        help="Loop the motion.",
    )

    parser.add_argument(
        "--record_video",   # 是否录制可视化视频
        default="/home/liao/ros_workbase/RL_workbase/GMR/h1_output/videos/h1_motion.mp4",
        action="store_true",
        help="Record the video.",
    )

    parser.add_argument(
        "--rate_limit", #是否按真实时间播放
        default=False,
        action="store_true",
        help="Limit the rate of the retargeted robot motion to keep the same as the human motion.",
    )

    args = parser.parse_args()


    SMPLX_FOLDER = HERE / ".." / "assets" / "body_models"
    
    
    # Load SMPLX trajectory
    # 读取 .npx 动作文件，加载 SMPL-X 模型。 
    # 得到：每帧人体姿态、骨骼信息、真实人体身高。
    # 为什么要真实人体身高? 因为后面做 scale （人 → 机器人）
    smplx_data, body_model, smplx_output, actual_human_height = load_smplx_file(
        args.smplx_file, SMPLX_FOLDER
    )
    
    # align fps
    # 帧率对齐：把陨石动作统一到 30 FPS 。输出：每一帧的 SMPL-X 数据 + 对齐后的帧率fps
    # 本质类似于 Isaac gym / rl 里做的时间重采样
    tgt_fps = 30
    smplx_data_frames, aligned_fps = get_smplx_data_offline_fast(smplx_data, body_model, smplx_output, tgt_fps=tgt_fps)
    
   
    # Initialize the retargeting system
    # 初始化重定向器（核心模块）：把人类骨骼动作映射到机器人关节空间。
    # 在重定向器里一般会做：骨骼匹配、尺度缩放、IK/优化、约束处理（关节限制）
    retarget = GMR(
        actual_human_height=actual_human_height,
        src_human="smplx",
        tgt_robot=args.robot,
    )
    # 可视化器
    robot_motion_viewer = RobotMotionViewer(robot_type=args.robot,
                                            motion_fps=aligned_fps,
                                            transparent_robot=0,
                                            record_video=args.record_video,
                                            video_path=f"videos/{args.robot}_{args.smplx_file.split('/')[-1].split('.')[0]}.mp4",)
    

    curr_frame = 0
    # FPS measurement variables
    fps_counter = 0
    fps_start_time = time.time()
    fps_display_interval = 2.0  # Display FPS every 2 seconds
    
    if args.save_path is not None:
        save_dir = os.path.dirname(args.save_path)
        if save_dir:  # Only create directory if it's not empty
            os.makedirs(save_dir, exist_ok=True)
        qpos_list = []
    
    # Start the viewer
    i = 0

    while True:
        if args.loop:
            i = (i + 1) % len(smplx_data_frames)    # 帧推进，如果循环播放则取模回到开头
        else:
            i += 1
            if i >= len(smplx_data_frames):
                break
        
        # FPS measurement
        fps_counter += 1
        current_time = time.time()
        if current_time - fps_start_time >= fps_display_interval:
            actual_fps = fps_counter / (current_time - fps_start_time)  # fps 统计（性能监控）
            print(f"Actual rendering FPS: {actual_fps:.2f}")
            fps_counter = 0
            fps_start_time = current_time
        
        # Update task targets.
        smplx_data = smplx_data_frames[i]   # 取一帧人体数据

        # retarget
        qpos = retarget.retarget(smplx_data)    # 动作重定向 human → robot

        # visualize
        robot_motion_viewer.step(   # 可视化
            root_pos=qpos[:3],  # 机器人位置
            root_rot=qpos[3:7], # 机器人姿态
            dof_pos=qpos[7:],   # 关节角度
            human_motion_data=retarget.scaled_human_data,   # 可视化人体骨骼（可选）
            # human_motion_data=smplx_data,
            human_pos_offset=np.array([0.0, 0.0, 0.0]),
            show_human_body_name=False,
            rate_limit=args.rate_limit, # 是否按真实时间播放
            follow_camera=True, # 原为 False，改成 True 以便更好地观察机器人动作
        )
        if args.save_path is not None:
            qpos_list.append(qpos)  # 保存轨迹数据
            
    if args.save_path is not None:
        import pickle
        root_pos = np.array([qpos[:3] for qpos in qpos_list])
        # save from wxyz to xyzw 不同引擎的 四元数顺序不一样，这里统一成 xyzw
        root_rot = np.array([qpos[3:7][[1,2,3,0]] for qpos in qpos_list])
        dof_pos = np.array([qpos[7:] for qpos in qpos_list])
        local_body_pos = None
        body_names = None
        
        motion_data = {     # 数据保存
            "fps": aligned_fps,
            "root_pos": root_pos,
            "root_rot": root_rot,
            "dof_pos": dof_pos,
            "local_body_pos": local_body_pos,
            "link_body_list": body_names,
        }
        with open(args.save_path, "wb") as f:
            pickle.dump(motion_data, f)
        print(f"Saved to {args.save_path}")
        '''
        最终输出的数据结构：
            保存的是一个 Pickle:
            motion_data = {
                fps,
                root_pos:[T,3]
                root_rot:[T,4]  # xyzw
                dof_pos:[T, N_dof]
                local_body_pos: None  # 可选的人体骨骼位置（如果需要在机器人轨迹里包含人体骨骼数据的话）
                link_body_list: None  # 可选的骨骼名称列表（如果需要的话）
            }
        '''
      
    robot_motion_viewer.close()
