import numpy as np
import torch


class InspireSynergyMapper:
    """
    Inspire RH56DFTP synergy compression.

    Input:
        12 controllable Inspire joints

    Output:
        3 synergy values:
            0 finger curl
            1 thumb opposition
            2 finger spread
    """

    def __init__(self, device="cuda"):

        self.device = device

        # calibration values
        # da modificare dopo calibrazione reale

        self.open_pose = np.array([
            1.34,
            1.34,
            1.40,
            1.40,
            1.70,
            1.70,
            1.55,
            1.55,
            1.30,
            0.50,
            0.80,
            1.20
        ])

        self.closed_pose = np.array([
            0.5,
            0.5,
            0.8,
            0.8,
            0.2,
            0.2,
            0.4,
            0.4,
            1.0,
            1.8,
            1.8,
            1.8
        ])



    def joints_to_synergy(self, q):

        q=np.asarray(q)


        # normalize joint motion

        alpha = (
            q-self.open_pose
        ) / (
            self.closed_pose-self.open_pose
        )

        alpha=np.clip(alpha,0,1)



        # finger curl
        #
        # index/middle/ring/little
        #

        finger = np.mean(
            alpha[
                [2,3,4,5,6,7]
            ]
        )


        #
        # thumb
        #
        thumb=np.mean(
            alpha[
                [9,10,11]
            ]
        )


        #
        # spread
        #
        spread=np.mean(
            alpha[
                [0,1]
            ]
        )


        return np.array(
            [
                finger,
                thumb,
                spread
            ],
            dtype=np.float32
        )



    def synergy_to_joints(self,s):

        finger,thumb,spread=s


        q=self.open_pose.copy()



        #
        # finger curl
        #

        q[
            [2,3,4,5,6,7]
        ] += finger * (
            self.closed_pose[
                [2,3,4,5,6,7]
            ]
            -
            self.open_pose[
                [2,3,4,5,6,7]
            ]
        )


        #
        # thumb
        #

        q[
            [9,10,11]
        ] += thumb * (
            self.closed_pose[
                [9,10,11]
            ]
            -
            self.open_pose[
                [9,10,11]
            ]
        )


        #
        # spread
        #

        q[
            [0,1]
        ] += spread * (
            self.closed_pose[
                [0,1]
            ]
            -
            self.open_pose[
                [0,1]
            ]
        )


        return q



    def to_inspire_24(self,q12):

        """
        Expand 12 DOF to Inspire 24 DOF mimic structure
        """

        q24=np.zeros(24)


        # your current mapping
        q24[
            [
            0,1,
            10,11,
            20,22
            ]
        ] = q12[
            [
            4,6,
            0,2,
            3,3
            ]
        ]


        # simpler fallback:
        # duplicate mimic joints

        q24[0]=q12[4]
        q24[1]=q12[6]

        q24[10]=q12[0]
        q24[11]=q12[2]

        q24[12]=q12[11]
        q24[13]=q12[9]

        q24[20]=q12[3]
        q24[22]=q12[3]


        return q24



if __name__=="__main__":


    mapper=InspireSynergyMapper()


    q=np.array([
        1.343,
        1.343,
        1.40,
        1.40,
        1.69,
        1.69,
        1.55,
        1.55,
        1.30,
        0.50,
        0.80,
        1.20
    ])


    s=mapper.joints_to_synergy(q)

    print("SYNERGY:")
    print(s)


    q_rec=mapper.synergy_to_joints(s)

    print("\nRECONSTRUCTED:")
    print(q_rec)