import math
from tabulate import tabulate as tb

class Decision:
    def __init__(self):
        self.WEIGHT = 'weights/yolov8n-pose.pt'
        self.HUMAN_ANGLE = 25
        self.ASPECT_RATIO = 0.6
        self.Vertical_threshold = 30
        self.Horizontal_threshold = 30
        self.ATHERPOSE = 0

    def is_fallen(self,keypoints,boxes):
        Left_Shoulder = keypoints[5][:2]
        if Left_Shoulder[0] + Left_Shoulder[1] == 0: self.ATHERPOSE += 1
        Right_Shoulder = keypoints[6][:2]
        if Right_Shoulder[0] + Right_Shoulder[1] == 0: self.ATHERPOSE += 1
        Left_Hip = keypoints[11][:2]
        if Left_Hip[0] + Left_Hip[1] == 0: self.ATHERPOSE += 1
        Right_Hip = keypoints[12][:2]
        if Right_Hip[0] + Right_Hip[1] == 0: self.ATHERPOSE += 1
        Left_Knee = keypoints[13][:2]
        if Left_Knee[0] + Left_Knee[1] == 0: self.ATHERPOSE += 1
        Right_Knee = keypoints[15][:2]
        if Right_Knee[0] + Right_Knee[1] == 0: self.ATHERPOSE += 1
        Left_Ankle = keypoints[15][:2]
        if Left_Ankle[0] + Left_Ankle[1] == 0: self.ATHERPOSE += 1
        Right_Ankle = keypoints[16][:2]
        if Right_Ankle[0] + Right_Ankle[1] == 0: self.ATHERPOSE += 1

        Shoulders_c = [(Left_Shoulder[0]+Right_Shoulder[0]) // 2,
                       (Left_Shoulder[1]+Right_Shoulder[1]) // 2]

        hips_c = [(Left_Hip[0]+Right_Hip[0]) // 2,
                  (Left_Hip[1]+Right_Hip[1]) // 2]

        Knee_c = [(Left_Knee[0]+Right_Knee[0]) // 2,
                  (Left_Knee[1]+Right_Knee[1]) // 2]

        Ankle_c = [(Left_Ankle[0] + Right_Ankle[0]) // 2,
                  (Left_Ankle[1] + Right_Ankle[1]) // 2]

        '''计算身体中心线与水平线夹角'''
        human_angle = self.getAnglebyline([Shoulders_c,hips_c],[[0, 0], [10, 0]])
        '''计算检测区域宽高比'''
        aspect_ratio = self.aspectRatio(boxes)
        '''计算肩部中心点与胯部中心点的垂直距离差'''
        human_shoulderhip = abs(Shoulders_c[1]-hips_c[1])

        '''计算肩部胯部膝盖夹角'''
        Hip_Knee_Shoulders_angle = self.getAnglebypoint(Shoulders_c,hips_c,Knee_c)
        Hip_Knee_Right_angle = self.getAnglebypoint(Right_Shoulder.tolist(),Right_Hip.tolist(),Right_Knee.tolist())

        '''计算胯部膝盖小腿夹角'''
        Ankle_Knee_Hip_angle = self.getAnglebypoint(hips_c,Knee_c,Ankle_c)
        Ankle_Knee_Right_angle = self.getAnglebypoint(Right_Hip.tolist(), Right_Knee.tolist(), Right_Ankle.tolist())

        '''计算胯部膝盖是否处于相似的垂直位置'''
        vertical_threshold =  Left_Knee[1] - Left_Shoulder[1]

        '''计算胯部膝盖是否处于相似的水平位置'''
        horizontal_threshold = Left_Shoulder[0] - Left_Knee[0]

        status_score = {'Stand': 0.0,
                        'Fall': 0.0,
                        'Sit': 0.0,
                        'other':0.0}
        _weight=''

        if self.ATHERPOSE>=8: status_score['other'] += 5.6
        '''判断Shoulder、Hip、Knee是否被检测到'''
        if Knee_c[0]== 0 and Knee_c[1]== 0 and hips_c[0]==0 and hips_c[1] == 0:
            status_score['Sit'] += 0.69
            status_score['Fall'] += -0.8*2
            status_score['Stand'] += -0.8*2
            _weight = f'[1]Sit:+0.2, Fall:-1.6 ,Stand: -1.6'

        elif Shoulders_c[1] == 0 and Shoulders_c[0] == 0 and hips_c[0]==0 and hips_c[1] == 0:
            status_score['Sit'] += -0.8 * 2
            status_score['Fall'] += -0.8 * 2
            status_score['Stand'] += 0.69
        else:
            if 180>Ankle_Knee_Hip_angle[1]>125 and aspect_ratio[0] < self.ASPECT_RATIO:
                status_score['Stand'] += 1.6
            if 25>Ankle_Knee_Hip_angle[1]>-25 and aspect_ratio[0] > 1 / self.ASPECT_RATIO:
                status_score['Fall'] += 1.6
            if 125 > Ankle_Knee_Hip_angle[1] > 75:
                status_score['Sit'] += 0.6
            _weight = f'[1]Sit:+0.2, Fall:-1.6 ,Stand: -1.6'

        '''身体中心线与水平线夹角+-25'''
        if human_angle in range(-self.HUMAN_ANGLE, self.HUMAN_ANGLE):
            status_score['Fall'] += 0.8
            status_score['Sit'] += 0.1
            _weight=f'{_weight}, [2]Fall:+0.8, Sit:+0.1'
        else:
            status_score['Fall'] += 0.2*((90-human_angle)/90)
            _weight = f'{_weight}, [3]Fall:+{0.8*((90-human_angle)/90)}'

        '''宽高比小与0.6则为站立'''
        if (aspect_ratio[0] < self.ASPECT_RATIO and human_angle in range(65, 115)):
            status_score['Stand'] += 0.8
            _weight = f'{_weight}, [4]Stand:+0.8'

        elif (aspect_ratio[0] > 1 / self.ASPECT_RATIO):  # 5/3
            status_score['Fall'] += 0.8
            _weight = f'{_weight}, [5]Fall:+0.8'

        if vertical_threshold < self.Vertical_threshold:
            status_score['Fall'] += 0.6
            status_score['Sit'] += -0.15
        if horizontal_threshold < self.Horizontal_threshold:
            status_score['Fall'] += 0.6
            status_score['Sit'] += -0.15


        if 25 < Hip_Knee_Shoulders_angle[1] < 145 and 75 < human_angle <125:
            status_score['Sit'] += 0.8
            status_score['Stand'] += -0.035
            if vertical_threshold > self.Vertical_threshold:
                status_score['Sit'] += +0.15
            _weight = f'{_weight}, [6]Stand:-0.035, Sit:+0.15'
        elif Hip_Knee_Shoulders_angle[1] > 120 and 75 < human_angle <125:
            status_score['Stand'] += 0.2
        elif Hip_Knee_Shoulders_angle[1] > 120 and -25 < human_angle <25:
            status_score['Fall'] += 0.2
        else:
            status_score['Fall'] += 0.05
            status_score['Stand'] += 0.05
            _weight = f'{_weight}, [7]Stand:+0.05, Fall:+0.05'

        if 25 < Ankle_Knee_Hip_angle[1] < 145 and 45 < human_angle <125:
            status_score['Sit'] += 0.8
            status_score['Stand'] += -0.035
            if vertical_threshold > self.Vertical_threshold:
                status_score['Sit'] += +0.15
            _weight = f'{_weight}, [8]Stand:+0.035, Sit:+0.15'
        else:
            status_score['Fall'] += 0.05
            status_score['Stand'] += 0.05
            _weight = f'{_weight}, [9]Stand:+0.05, Sit:+0.05'

        if 65 < Hip_Knee_Right_angle[1] < 145 and 45 < human_angle <125:
            status_score['Sit'] += 0.8
            if vertical_threshold > self.Vertical_threshold:
                status_score['Sit'] += +0.15
        else:
            status_score['Fall'] += 0.05
            status_score['Stand'] += 0.05

        print(_weight)
        status_score['other'] = 0.0

        score_max, status_max = max(zip(status_score.values(), status_score.keys()))

        '''输出计算参数'''
        header = ['检测类型 ', '计算结果']
        row = [['关键点',keypoints[0][:3]],
               ['肩部中心点',Shoulders_c],
               ['胯部中心点' ,hips_c],
               ['小腿中心点' ,Knee_c],
               ['肘部中心点' ,Ankle_c],
               ['身体中心线与水平线夹角', human_angle],
               ['宽高比', f'{aspect_ratio[0]} ,w:{aspect_ratio[1]} ,H:{aspect_ratio[2]}'],
               ['肩部中心点与胯部中心点的垂直距离差', human_shoulderhip],
               ['肩部胯部膝盖中心点夹角', Hip_Knee_Shoulders_angle],
               ['胯部膝盖小腿中心点夹角', Ankle_Knee_Hip_angle],
               ['右肩部胯部膝盖夹角', Hip_Knee_Right_angle],
               ['右胯部膝盖小腿夹角', Ankle_Knee_Right_angle],
               ['胯部膝盖是否处于相似的垂直位置', vertical_threshold],
               ['估计结果', status_score]]
        print(tb(row, header, tablefmt='psql'))

        return status_max

    def getAnglebyline(self,line1, line2):
        """
        计算两条线段之间的夹角
        :param line1:[[3.0, 8.0], [5.0, 10.0]]
        :param line2:[[6.0, 1.0], [6.0, 15.0]]
        :return:
        """
        try:
            dx1 = line1[0][0] - line1[1][0]
            dy1 = line1[0][1] - line1[1][1]
            dx2 = line2[0][0] - line2[1][0]
            dy2 = line2[0][1] - line2[1][1]
            angle1 = math.atan2(dy1, dx1)
            angle1 = int(angle1 * 180 / math.pi)
            # print(angle1)
            angle2 = math.atan2(dy2, dx2)
            angle2 = int(angle2 * 180 / math.pi)
            # print(angle2)
            if angle1 * angle2 >= 0:
                insideAngle = abs(angle1 - angle2)
            else:
                insideAngle = abs(angle1) + abs(angle2)
                if insideAngle > 180:
                    insideAngle = 360 - insideAngle
            insideAngle = insideAngle % 180
            return insideAngle
        except ZeroDivisionError:
            print("线段不存在，无法计算两条直线夹角。")

    def aspectRatio(self,boxes):
        try:
            x1, y1, x2, y2 = boxes
            W = x2-x1
            H = y2-y1
            aspect_ratio = W / H
            return [aspect_ratio,W,H]
        except ZeroDivisionError:
            print("高度不能为0，无法计算宽高比。")

    def getAnglebypoint(self, point_1, point_2, point_3):
        """
        根据三点坐标计算夹角
        :param point_1: 点1坐标
        :param point_2: 点2坐标
        :param point_3: 点3坐标
        :return: 返回任意角的夹角值，这里只是返回点2的夹角
        """
        try:
            a = math.sqrt((point_2[0] - point_3[0]) * (point_2[0] - point_3[0]) + (point_2[1] - point_3[1]) * (
                        point_2[1] - point_3[1]))
            b = math.sqrt((point_1[0] - point_3[0]) * (point_1[0] - point_3[0]) + (point_1[1] - point_3[1]) * (
                        point_1[1] - point_3[1]))
            c = math.sqrt((point_1[0] - point_2[0]) * (point_1[0] - point_2[0]) + (point_1[1] - point_2[1]) * (
                        point_1[1] - point_2[1]))
            A = math.degrees(math.acos((a * a - b * b - c * c) / (-2 * b * c)))
            B = math.degrees(math.acos((b * b - a * a - c * c) / (-2 * a * c)))
            C = math.degrees(math.acos((c * c - a * a - b * b) / (-2 * a * b)))
            return [A,B,C]
        except ZeroDivisionError:
            return [0, 0, 0]
