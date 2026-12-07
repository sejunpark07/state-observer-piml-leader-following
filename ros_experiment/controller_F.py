import rospy
from geometry_msgs.msg import Twist
import sys, select, termios, tty

rospy.init_node("leader_and_follow")

twist = Twist()
cmd_pub = rospy.Publisher("/turtlebot2/cmd_vel", Twist, queue_size=1)

def move(linear, angular):
    twist.linear.x = linear
    twist.angular.z = angular
    cmd_pub.publish(twist)
    
def keyboard_control():
    linear_speed = 0.9 
    angular_speed = 0.6

    while True:
        key = getKey()
        if key == 'w':
            move(linear_speed, 0.0)  
        elif key == 'a':
            move(0.0, angular_speed)  
        elif key == 'd':
            move(0.0, -angular_speed)  
        elif key == 'x':
            move(-linear_speed, 0.0)  
        else:
            move(0.0, 0.0)  

def getKey():
    tty.setraw(sys.stdin.fileno())
    rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
    if rlist:
        key = sys.stdin.read(1)
    else:
        key = ''
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
    return key

if __name__ == "__main__":
    settings = termios.tcgetattr(sys.stdin)
    try:
        keyboard_control()
    except rospy.ROSInterruptException:
        pass
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)