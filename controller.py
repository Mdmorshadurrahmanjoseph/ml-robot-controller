
def robot_controller(front, left, right):
    if front >= 40:
        return "FORWARD"
    elif left < 30 and right < 30:
        return "STOP"
    elif left > right:
        return "LEFT"
    else:
        return "RIGHT"
