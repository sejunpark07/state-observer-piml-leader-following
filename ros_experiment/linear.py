import rospy
from geometry_msgs.msg import Twist

twist = Twist()

rospy.init_node("linear")

cmd_pub = rospy.Publisher("cmd_vel", Twist, queue_size=1)

def drive(linear, angular):
    
    twist.linear.x = linear
    twist.linear.z = angular
    for _ in range(100):

        cmd_pub.publish(twist)
        rospy.sleep(0.2)

drive(0.2, 0)   
