import rospy
from geometry_msgs.msg import Twist, PoseStamped
from std_msgs.msg import Time
import numpy as np
twist = Twist()
Velocity = Twist()
Position = PoseStamped()
        
vr = 0
wr = 0
ti = 0.01
# disired_distance = 1.0
leader_data_buffer = []
rospy.init_node('robot_data_check')
tf = 20
ti = 0.01
tspan = np.arange(0, tf, ti)

sample_size = len(tspan)

Follower = np.zeros((3, sample_size))
Follower[:,0] = np.array([0, 0, 0])

def Velocity_callback(Velocity):
    
    rospy.loginfo("Receive Linear and Angular : linear={}, angular={}".format(Velocity.linear.x, Velocity.angular.z))
    global vr, wr
    # distance_error = data.linear.x - disired_distance
    # vr = data.linear.x * distance_error
    vr = Velocity.linear.x
    wr = Velocity.angular.z
    leader_data_buffer.append((vr, wr))

def Position_callback(Position):
    
    rospy.loginfo("Recevice Position_X, Position_Y : X={}, Y={}".format(Position.pose.position.x, Position.pose.position.y))
    
rospy.Subscriber("Velcity_Data", Twist, Velocity_callback)
rospy.Subscriber("Position_Data", PoseStamped, Position_callback)

cmd_pub = rospy.Publisher("/turtlebot2/cmd_vel", Twist, queue_size = 1)
Velocity_pub = rospy.Publisher("Velocity_Data", Twist, queue_size = 10)
Position_pub = rospy.Publisher("Position_Data", PoseStamped, queue_size = 10)

rate = rospy.Rate(10)

i = 0
j = 0

start_time = rospy.get_time()
#rospy.loginfo("State time: {}".format(start_time))
fixed_velocity_duration = rospy.Duration(2)

while not rospy.is_shutdown():
    #current_time = rospy.get_time()
    rospy.loginfo("i = {}".format(i))
    if j < 12:
        Velocity.linear.x = 0.6
        Velocity.angular.z = 0.0
        #cmd_pub.publish(twist)
    elif j>=12:
        #if leader_data_buffer:
        #   vr1, wr1 = leader_data_buffer[0]
        #del leader_data_buffer[0]   
        vr_true = 1 + (0.5 * np.sin(2 * np.pi * (ti * i + 2) / 6 + 1) + 0.5 * np.cos(
            4 * np.pi * (ti * i + 2) / 6) + 1) * 1 / np.sqrt((ti * i + 2) + 1)
        wr_true = 1 - (0.5 * np.sin(2 * np.pi * (ti * i + 2) / 6 + 1) + 0.5 * np.cos(
            4 * np.pi * (ti * i + 2) / 6) + 1) * 1 / np.sqrt((ti * i + 2) + 1)
        i = i+1

        Velocity.linear.x = vr_true
        Velocity.angular.z = wr_true
        
        Position.pose.position.x = Follower
        Position.pose.position.y = Follower
        rospy.loginfo("Follow Position : x = {}, y = {}".format(Follower[0, i], Follower[1, i]))
        rospy.loginfo("Follow Velocity : linear = {}, angular = {}".format(vr_true, wr_true))

    #rospy.loginfo("linear: {}, angular: {}".format(data.linear.x, data.angular.z))
    #rospy.loginfo("Current time: {}, Start time: {}".format(current_time, start_time))
    j = j+1
    
    cmd_pub.publish(Velocity)
    Velocity_pub.publish(Velocity)
    Position_pub.publish(Position)
    
    rate.sleep()